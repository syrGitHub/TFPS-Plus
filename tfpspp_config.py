"""Edit this block; the original run_longExp.py CLI is unchanged."""
from types import SimpleNamespace

TFPSPP = dict(
    use_ucpi=True,  # Required: this no-s variant has no original PI fallback.
    use_uaea=True,
    extension_branches='both',  # Required 'both' in the no-s variant.
    evidence_temperature=1.0,
    beta_evi=0.1,
    gamma_evi=0.001,
    T_k_min=1, F_k_min=1,
    T_k_max=None, F_k_max=None,  # None => min(4, number of experts)
    router_noise='none',
)


def resolve_config(args):
    cfg = SimpleNamespace(**vars(args))
    for key, default in TFPSPP.items():
        setattr(cfg, key, getattr(args, key, default))
    for prefix in ['T', 'F']:
        k = getattr(cfg, prefix+'_num_expert')
        if getattr(cfg, prefix+'_k_max') is None:
            setattr(cfg, prefix+'_k_max', min(4, k))
        if k == 1:
            setattr(cfg, prefix+'_budget', 1.0)
    if not cfg.use_ucpi or cfg.extension_branches != 'both':
        raise ValueError("The no-s variant requires use_ucpi=True and extension_branches='both'; use_uaea=False still supports fixed-k ablation")
    if cfg.router_noise != 'none':
        raise ValueError('Unified hard routing requires router_noise=none')
    return cfg
