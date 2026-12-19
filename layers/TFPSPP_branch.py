"""Reuse TFPS encoders and patch projection; insert UCPI/UAEA before MoPE."""
import torch
from utils.amp_compat import autocast_context
from torch import nn

from layers.PatchTST_MoE_backbone_cluster_time import TSTiEncoder as TimeEncoder
from layers.PatchTST_MoE_backbone_cluster_frequency import TSTiEncoder as FrequencyEncoder
from layers.UCPI import SubspaceEnergy, UCPI
from layers.UAEA import PatternMoE


class FloatFourier(nn.Module):
    def forward(self, x):
        # CUDA half FFT has restrictions on transform lengths; FP32 avoids them.
        with autocast_context(device_type=x.device.type, enabled=False):
            y = torch.fft.fft(torch.fft.fft(x.float(), dim=-1), dim=-2).real
        return y.to(x.dtype)


def flatten_tokens(z):
    """[B,C,D,N] -> [B,N,C*D]; SAME token ordering for PI and experts."""
    b, c, d, n = z.shape
    return z.permute(0, 3, 1, 2).contiguous().reshape(b, n, c*d)


class TFPSPPBranch(nn.Module):
    def __init__(self, cfg, domain, n_in, n_out):
        super().__init__()
        prefix = 'T' if domain == 'time' else 'F'
        k = getattr(cfg, prefix+'_num_expert')
        top_k = getattr(cfg, prefix+'_top_k')
        if domain not in ('time', 'frequency'):
            raise ValueError('domain must be time or frequency')
        if not cfg.use_ucpi or cfg.extension_branches != 'both':
            raise ValueError('The no-s variant requires UCPI in both branches')
        self.domain = domain
        self.backbone = (TimeEncoder if domain == 'time' else FrequencyEncoder)(
            c_in=cfg.enc_in, patch_num=n_in, patch_len=cfg.patch_len,
            n_layers=cfg.e_layers, d_model=cfg.d_model, n_heads=cfg.n_heads,
            d_ff=cfg.d_ff, dropout=cfg.dropout)
        if domain == 'frequency':
            for layer in self.backbone.encoder.layers:
                layer.self_FNet = FloatFourier()
        self.project = nn.Linear(n_in, n_out)
        self.cluster = SubspaceEnergy(cfg.enc_in*cfg.d_model, k)
        self.ucpi = UCPI(cfg.evidence_temperature)
        k_max = getattr(cfg, prefix+'_k_max')
        k_max = k if k_max is None else k_max
        self.SaprseMoE = PatternMoE(
            cfg.enc_in*cfg.d_model, k, top_k, adaptive=bool(cfg.use_uaea),
            k_min=getattr(cfg, prefix+'_k_min'), k_max=k_max,
            router_noise=cfg.router_noise)

    def forward(self, patches, compute_aux=False):
        z = self.project(self.backbone(patches))
        b, c, d, n = z.shape
        tokens = flatten_tokens(z)
        energy = self.cluster(tokens.reshape(b*n, c*d))
        p, u, ucpi_losses, diagnostics = self.ucpi(energy, compute_aux=compute_aux)
        zero = p.sum() * 0.0
        routed, budget_loss, route_stats = self.SaprseMoE(tokens, p, u)
        output = routed.reshape(b, n, c, d).permute(0, 2, 3, 1)
        if self.domain == 'frequency':
            with autocast_context(device_type=output.device.type, enabled=False):
                output = torch.fft.ifft(torch.fft.ifft(output.float(), dim=-2), dim=-1).real
        losses = {'basis': self.cluster.basis_loss() if compute_aux else zero,
                'ucpi_ce': ucpi_losses['ce'], 'evi_reg': ucpi_losses['evi_reg'],
                'budget': budget_loss}
        diagnostics.update(route_stats)
        diagnostics['routing_affinity'] = p.detach()
        return p, output, losses, diagnostics