"""Uncertainty-based hard routing shared by training and inference."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from layers.SparseMoE import Expert

class UAEA(nn.Module):
    """
    根据不确定性执行动态硬路由。
    训练和推理使用相同的专家数量映射与选择规则。

    为兼容原调用，暂时保留 budget、temperature、
    detach_uncertainty 参数，但本实现不使用它们。
    """

    def __init__(self, num_experts, k_min=1, k_max=None, budget=2.0,
        temperature=0.5, detach_uncertainty=True):
        super().__init__()

        if k_max is None:
            k_max = num_experts

        if not 1 <= k_min <= k_max <= num_experts:
            raise ValueError(
                "Require 1 <= k_min <= k_max <= num_experts"
            )

        self.num_experts = num_experts
        self.k_min = k_min
        self.k_max = k_max

    def forward(self, scores, uncertainty):
        # 1. 专家数量为离散决策，不通过该路径反向传播。
        u = uncertainty.detach().float().clamp(0.0, 1.0)

        count_continuous = (
            self.k_min
            + (self.k_max - self.k_min) * u
        )

        k_hard = torch.floor(
            count_continuous + 0.5
        ).long().clamp(self.k_min, self.k_max)

        # 2. 计算每个专家在当前 token 中的排名。
        order = torch.sort(
            scores,
            dim=-1,
            descending=True,
            stable=True,
        ).indices

        ranks = torch.empty_like(order)

        rank_values = torch.arange(
            1,
            self.num_experts + 1,
            device=scores.device,
        ).expand_as(order)

        ranks.scatter_(-1, order, rank_values)

        # 3. 训练和推理都只分发到前 k_hard 个专家。
        dispatch = ranks <= k_hard.unsqueeze(-1)

        # 4. 只在入选专家之间计算融合权重。
        logits = scores.float().masked_fill(
            ~dispatch, float("-inf")
        )
        weights = F.softmax(logits, dim=-1)

        #selected_p = scores.float().masked_fill(~active, 0.0)
        #weights = selected_p / selected_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        # 5. 没有可学习数量映射，不再添加软预算损失。
        # 返回零值以兼容现有损失汇总接口。
        budget_loss = scores.sum() * 0.0

        executed = dispatch.sum(-1)

        return weights, dispatch, budget_loss, {
            # 保留旧字段名以兼容诊断代码。
            # k_soft 此处仅表示取整前数量，不是训练软掩码。
            "k_soft": count_continuous.detach(),
            "k_hard": k_hard.detach(),
            "soft_active": executed.float().detach(),
            "executed": executed.detach(),
        }

class PatternMoE(nn.Module):
    """Keep the original Expert MLPs, replace only routing and dispatch.

    router_noise=train allows a matched noisy-training baseline, but eval never
    adds noise. For UCPI/UAEA experiments use the default 'none' for all variants.
    """
    def __init__(self, n_embed, num_experts, top_k, adaptive=False, **kwargs):
        super().__init__()
        if not 1 <= top_k <= num_experts:
            raise ValueError('top_k must lie in [1,num_experts]')
        self.top_k, self.num_experts = top_k, num_experts
        self.router_noise = kwargs.pop('router_noise', 'none')
        self.experts = nn.ModuleList([Expert(n_embed) for _ in range(num_experts)])
        self.allocator = UAEA(num_experts, **kwargs) if adaptive else None

    def forward(self, x, scores, uncertainty):
        flat = x.reshape(-1, x.shape[-1])
        if scores.shape != (flat.shape[0], self.num_experts):
            raise ValueError('PI token order/shape must match MoPE tokens')
        logits = scores.float()
        if self.training and self.router_noise == 'train':
            logits = logits + torch.randn_like(logits) * F.softplus(logits)
        if self.allocator is not None:
            weights, active, budget_loss, stats = self.allocator(logits, uncertainty)
        else:
            order = torch.sort(logits, dim=-1, descending=True, stable=True).indices
            active = torch.zeros_like(logits, dtype=torch.bool)
            active.scatter_(-1, order[:, :self.top_k], True)
            weights = F.softmax(logits.masked_fill(~active, float('-inf')), dim=-1)
            budget_loss = logits.sum() * 0
            count = logits.new_full((flat.shape[0],), self.top_k)
            stats = {'k_soft': count, 'k_hard': count.long(), 'soft_active': count, 'executed': count}
        out = torch.zeros_like(flat)
        for j, expert in enumerate(self.experts):
            selected = torch.nonzero(active[:, j], as_tuple=False).squeeze(-1)
            if selected.numel():
                values = expert(flat.index_select(0, selected))
                weighted = values * weights.index_select(0, selected)[:, j:j+1].to(values.dtype)
                out = out.index_add(0, selected, weighted.to(out.dtype))
        stats['usage'] = active.detach().sum(0)
        return out.reshape_as(x), budget_loss, stats
