"""Subspace PI and evidential calibration. No true pattern labels are assumed."""
import math

import torch
from utils.amp_compat import autocast_context
from torch import nn
from torch.nn import functional as F


def refined_target(probabilities):
    """Original DEC-style target; detach the entire teacher calculation."""
    with torch.no_grad():
        p = probabilities.detach().float().clamp_min(1e-8)
        weight = p.square() / p.sum(dim=0, keepdim=True).clamp_min(1e-8)
        return weight / weight.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def normalized_entropy(p):
    if p.shape[-1] == 1:
        return p[..., 0] * 0.0
    p = p.float().clamp_min(1e-8)
    return (-(p * p.log()).sum(-1) / math.log(p.shape[-1])).clamp(0, 1)


class SubspaceEnergy(nn.Module):
    """Same squared projection energy as EDESC, with initialized rectangular D.

    Input [B*N_out, C*d_model]; each token includes ALL channels, as in this repo.
    D rows must equal the input dimension even when K does not divide C*d_model.
    """
    def __init__(self, n_embed, n_clusters):
        super().__init__()
        if not 1 <= n_clusters <= n_embed:
            raise ValueError('Require 1 <= K <= C*d_model')
        self.n_clusters = n_clusters
        self.d = n_embed // n_clusters
        self.D = nn.Parameter(torch.empty(n_embed, n_clusters * self.d))
        nn.init.orthogonal_(self.D)
        groups = torch.arange(n_clusters).repeat_interleave(self.d)
        self.register_buffer('cross_mask', groups[:, None] != groups[None, :], persistent=False)

    def forward(self, tokens):
        # Projection energies/Dirichlet operations stay FP32 under AMP.
        with autocast_context(device_type=tokens.device.type, enabled=False):
            projection = tokens.float() @ self.D.float()
            energy = projection.reshape(-1, self.n_clusters, self.d).square().sum(-1)

        return energy

    def basis_loss(self):
        """Keep the original basis constraints; no affinity or clustering KL."""
        with autocast_context(device_type=self.D.device.type, enabled=False):
            gram = self.D.float().T @ self.D.float()
            diagonal = torch.linalg.vector_norm(gram.diagonal() - 1)
            cross = torch.linalg.vector_norm(gram * self.cross_mask)
        return 1e-3 * (diagonal + cross)

class UCPI(nn.Module):
    """e=softplus(raw subspace energy), alpha=e+1; ranking is preserved.

    Loss = CE(detached refined p target, mean) + reg * KL(Dir(adjusted)||Dir(1)).
    adjusted=1+(1-target)*e suppresses evidence unsupported by soft pseudo labels.
    This is a soft-target adaptation of an evidential regularizer, NOT a guarantee
    of calibration. Posterior mean entropy and vacuity are reported separately.
    """
    def __init__(self, evidence_temperature=1.0):
        super().__init__()
        if evidence_temperature <= 0:
            raise ValueError('evidence_temperature must be positive')
        self.evidence_temperature = evidence_temperature

    def forward(self, energy, compute_aux=True):
        with autocast_context(device_type=energy.device.type, enabled=False):
            # Cap only as a numerical guard; large saturation must be diagnosed.
            scaled = energy.float() / self.evidence_temperature
            evidence = F.softplus(scaled).clamp_max(1e4)
            concentration = evidence + 1.0
            strength = concentration.sum(-1, keepdim=True)
            mean = concentration / strength
            k = mean.shape[-1]
            vacuity = k / strength.squeeze(-1)
            uncertainty = normalized_entropy(mean)
            ce = mean.sum() * 0.0
            regularizer = ce
            if compute_aux:
                target = refined_target(mean)
                ce = -(target * mean.clamp_min(1e-8).log()).sum(-1).mean()
                adjusted = 1.0 + (1.0 - target) * evidence
                total = adjusted.sum(-1, keepdim=True)
                kl = (torch.lgamma(total.squeeze(-1)) - torch.lgamma(adjusted).sum(-1)
                      - torch.lgamma(adjusted.new_tensor(float(k)))
                      + ((adjusted - 1.0) * (torch.digamma(adjusted) - torch.digamma(total))).sum(-1))
                regularizer = kl.clamp_min(0).mean()
        return mean, uncertainty, {'ce': ce, 'evi_reg': regularizer}, {
            'uncertainty': uncertainty.detach(), 'vacuity': vacuity.detach(),
            'strength': strength.squeeze(-1).detach(),
            'evidence_cap_fraction': (evidence >= 1e4).float().mean().detach(),
        }