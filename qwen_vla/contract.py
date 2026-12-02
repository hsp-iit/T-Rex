"""Architecture / checkpoint compatibility contract for the TAPTIC T-Rex variants.

Variants (see docs/taptic_ours/REPORT.md):
  vanilla     fixed tau=0.4, no risk tokens                 (the launched baseline)
              touch delays only with --tactile_async_touch 1 (asynchronous touch, docs/TOUCH_MODULES.md)
  multisplit  uniform tau in {0.2,0.4,0.6}, no risk tokens
  external    multisplit checkpoint + inference-time risk gate (no risk tokens)
  ours        risk tokens in both experts + multisplit + inference-time risk gate

`training_args.json["architecture"]` records the model layout. Loading enforces:
  * risk parameters in a checkpoint but not in the model   -> error (never dropped)
  * risk-token model from a risk-free checkpoint            -> the new parameters keep
    their fresh init and are LISTED in the log/report
  * any shape mismatch on a risk parameter                  -> error
  * other shape mismatches / unexpected keys                -> listed (pre-existing
    behaviour, e.g. a pretrain tactile MLP of a different width)
Checkpoints written before this contract have no "architecture" block; they are
treated as risk-free (they cannot contain risk parameters).

Force targets (docs/TAPTIC_FORCE_TARGETS.md): a model built with force_targets=5 (action_dim 26) declares
`force_targets: 5`; checkpoints without the key have none. Allowed: same force_targets on both sides, or the
GROWTH of a force-free checkpoint (action_dim A) into a force model (action_dim A + 5): the A old rows/columns of
the action-dimension tensors (FORCE_GROW_KEYS) are copied, the 5 new ones are zero (inputs: the force dims do not
change the action embedding at first; outputs: the force velocity starts at 0), and every grown tensor is listed in
the report (`force_grown`). Anything else (a force checkpoint into a force-free model, another force width, an
action_dim that does not differ by exactly 5) -> error.
"""
from typing import Optional

RISK_PREFIXES = ('risk_embedder_action.', 'risk_embedder_tactile.')
# tensors whose axis `axis` has the action dimension: input embedders (columns) and velocity heads (rows)
FORCE_GROW_KEYS = {'x_embedder.mlp.fc1.weight': 1, 'state_embedder.mlp.fc1.weight': 1,
                   'final_layer.mlp.fc2.weight': 0, 'final_layer.mlp.fc2.bias': 0,
                   'final_layer_tactile.mlp.fc2.weight': 0, 'final_layer_tactile.mlp.fc2.bias': 0}
FORCE_GROW_REQUIRED = ('x_embedder.mlp.fc1.weight', 'final_layer.mlp.fc2.weight', 'final_layer.mlp.fc2.bias')


def is_risk_key(k: str) -> bool:
    return k.startswith(RISK_PREFIXES)


def architecture_from_training_args(ta: Optional[dict]) -> dict:
    if not ta:
        return {'risk_tokens': False, 'source': 'none'}
    arch = ta.get('architecture')
    if arch is None:
        return {'risk_tokens': bool(ta.get('use_risk_tokens', 0)), 'source': 'pre-contract training_args'}
    return dict(arch, source='training_args.architecture')


def force_growth(model_arch: dict, ckpt_arch: dict) -> bool:
    """True when a force-free checkpoint is to be grown into a force-target model; raises on any other force
    mismatch. Absent keys = no force targets (every checkpoint written before the force targets)."""
    mf, cf = int(model_arch.get('force_targets', 0) or 0), int(ckpt_arch.get('force_targets', 0) or 0)
    if mf == cf:
        return False
    if cf and not mf:
        raise ValueError(f'checkpoint has force targets ({cf}) but the model was built without them '
                         '(--taptic_force_targets 1 is required to load it)')
    if cf:
        raise ValueError(f'checkpoint force_targets={cf} != model force_targets={mf}')
    ma, ca = model_arch.get('action_dim'), ckpt_arch.get('action_dim')
    if ma is not None and ca is not None and ma != ca + mf:
        raise ValueError(f'force-target growth needs checkpoint action_dim + {mf} == model action_dim '
                         f'(got {ca} + {mf} vs {ma})')
    return True


def check_architecture(model_arch: dict, ckpt_arch: dict):
    """Reject layouts that cannot be loaded faithfully (before touching weights)."""
    if ckpt_arch.get('risk_tokens') and not model_arch.get('risk_tokens'):
        raise ValueError('checkpoint has risk tokens but the model was built without them '
                         '(--use_risk_tokens 1 is required to load it; refusing to drop trained weights)')
    if (ckpt_arch.get('risk_tokens') and model_arch.get('risk_tokens')
            and ckpt_arch.get('risk_n_frequencies') not in (None, model_arch.get('risk_n_frequencies'))):
        raise ValueError('risk embedder frequency count differs from the checkpoint')
    grow = force_growth(model_arch, ckpt_arch)
    for k in ('action_dim', 'action_chunk'):
        if grow and k == 'action_dim':
            continue                      # checked by force_growth (exactly + force_targets)
        if k in ckpt_arch and k in model_arch and ckpt_arch[k] != model_arch[k]:
            raise ValueError(f'checkpoint {k}={ckpt_arch[k]} != model {k}={model_arch[k]}')
    return grow


def grow_force_tensors(model_sd: dict, state_dict: dict, n_new: int) -> dict:
    """Copies of the FORCE_GROW_KEYS tensors of `state_dict` padded with n_new zero rows/columns to the model's
    shape (old entries copied exactly). Raises unless every grown tensor differs from the model by exactly n_new on
    its action axis and the required tensors are present. Returns {key: grown tensor}."""
    import torch
    grown = {}
    for k, axis in FORCE_GROW_KEYS.items():
        if k not in state_dict or k not in model_sd:
            if k in FORCE_GROW_REQUIRED:
                raise ValueError(f'force-target growth: {k} missing from the checkpoint or the model')
            continue
        old, want = state_dict[k], model_sd[k]
        exp = list(old.shape)
        exp[axis] += n_new
        if list(want.shape) != exp:
            raise ValueError(f'force-target growth: {k} checkpoint {tuple(old.shape)} -> model {tuple(want.shape)}, '
                             f'expected {tuple(exp)}')
        new = torch.zeros(want.shape, dtype=old.dtype)
        idx = [slice(None)] * old.dim()
        idx[axis] = slice(0, old.shape[axis])
        new[tuple(idx)] = old
        grown[k] = new
    return grown


def load_with_contract(model, state_dict: dict, ckpt_arch: Optional[dict] = None, log=print) -> dict:
    """strict=False load with explicit accounting; returns a JSON-able report."""
    model_arch = model.architecture_contract()
    ckpt_arch = ckpt_arch or {'risk_tokens': any(is_risk_key(k) for k in state_dict), 'source': 'inferred'}
    grow = check_architecture(model_arch, ckpt_arch)
    force_grown = {}
    if grow:
        n_new = int(model_arch['force_targets'])
        g = grow_force_tensors(model.state_dict(), state_dict, n_new)
        force_grown = {k: [list(state_dict[k].shape), list(v.shape)] for k, v in g.items()}
        state_dict = {**state_dict, **g}
        log(f'[contract] force targets: grew {len(g)} action-dimension tensors by {n_new} (old entries copied, '
            f'new ones zero): {force_grown}')
    ckpt_risk = sorted(k for k in state_dict if is_risk_key(k))
    if ckpt_risk and not model_arch['risk_tokens']:
        raise ValueError(f'checkpoint contains risk parameters {ckpt_risk[:3]} but the model has none')
    if ckpt_arch.get('risk_tokens') and model_arch['risk_tokens'] and not ckpt_risk:
        raise ValueError('checkpoint declares risk tokens but carries no risk parameters')
    model_sd = model.state_dict()
    filtered, skipped = {}, []
    for k, v in state_dict.items():
        if k in model_sd and model_sd[k].shape != v.shape:
            if is_risk_key(k):
                raise ValueError(f'risk parameter {k}: checkpoint {tuple(v.shape)} != model {tuple(model_sd[k].shape)}')
            skipped.append(k)
        else:
            filtered[k] = v
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    new_risk = sorted(k for k in missing if is_risk_key(k))
    report = {'model_architecture': model_arch, 'checkpoint_architecture': ckpt_arch,
              'loaded': len(filtered) - len(unexpected), 'shape_mismatch_skipped': skipped,
              'missing': sorted(missing), 'unexpected': sorted(unexpected),
              'new_risk_parameters_initialized': new_risk,
              **({'force_grown': force_grown} if grow else {})}
    if skipped:
        log(f'[contract] skipped {len(skipped)} shape-mismatched keys: {skipped[:8]}')
    if new_risk:
        log(f'[contract] {len(new_risk)} NEW risk-token parameters are not in the checkpoint and keep '
            f'their fresh Xavier/zero-bias init: {new_risk}')
    other_missing = [k for k in missing if not is_risk_key(k)]
    if other_missing:
        log(f'[contract] {len(other_missing)} other missing keys (fresh init): {other_missing[:8]}')
    if unexpected:
        log(f'[contract] {len(unexpected)} unexpected checkpoint keys ignored: {sorted(unexpected)[:8]}')
    return report


# ── training variants (guard against mislabelled launches) ──────────────────

def risk_options(args):
    return {'head': float(getattr(args, 'risk_future_head_weight', 0.) or 0.),
            'probe': int(getattr(args, 'risk_future_probe', 0) or 0),
            'dropout': float(getattr(args, 'risk_dropout', 0.) or 0.),
            'oversample': float(getattr(args, 'risk_oversample', 1.) or 1.)}


def validate_risk_options(args):
    """Future-risk head/probe, risk dropout and oversampling need their inputs."""
    o = risk_options(args)
    errors = []
    if (o['head'] > 0 or o['probe'] or o['oversample'] > 1) and not getattr(args, 'risk_stats', ''):
        errors.append('future-risk head/probe and risk oversampling need --risk_stats')
    if o['head'] < 0 or not 0 <= o['dropout'] < 1:
        errors.append('risk_future_head_weight must be >= 0 and risk_dropout in [0, 1)')
    if o['dropout'] > 0 and not getattr(args, 'use_risk_tokens', 0):
        errors.append('risk_dropout only applies to risk tokens (--use_risk_tokens 1)')
    if o['oversample'] < 1 or o['oversample'] != int(o['oversample']):
        errors.append('risk_oversample must be an integer >= 1')
    if errors:
        raise ValueError('risk options: ' + '; '.join(errors))


def validate_variant(args):
    """If --variant is set, the flags must define exactly that variant."""
    validate_risk_options(args)
    v = getattr(args, 'variant', '') or ''
    if not v:
        return
    o = risk_options(args)
    mode = getattr(args, 'cascaded_split_mode', 'fixed')
    splits = set(float(x) for x in getattr(args, 'cascaded_splits', (.2, .4, .6)))
    risk_tokens = bool(getattr(args, 'use_risk_tokens', 0))
    delays = tuple(getattr(args, 'tactile_delay_ms', (0,)) or (0,))
    errors = []
    if v == 'vanilla':
        if mode != 'fixed' or getattr(args, 'cascaded_split_step', 6) != 6:
            errors.append('vanilla = fixed tau 0.4 (cascaded_split_mode fixed, split_step 6)')
        if risk_tokens:
            errors.append('vanilla has no risk tokens')
        if delays != (0,) and not int(getattr(args, 'tactile_async_touch', 0) or 0):
            errors.append('vanilla uses tactile_delay_ms [0] (the launched baseline) unless --tactile_async_touch 1')
        if o['head'] > 0 or o['probe'] or o['dropout'] > 0 or o['oversample'] > 1:
            errors.append('vanilla has no future-risk head/probe, risk dropout or oversampling')
    elif v in ('multisplit', 'ours'):
        if mode != 'multi' or splits != {.2, .4, .6}:
            errors.append(f'{v} = uniform multi-split over {{0.2, 0.4, 0.6}}')
        if v == 'multisplit' and risk_tokens:
            errors.append('multisplit has no risk tokens (an external gate is inference-only)')
        if v == 'multisplit' and (o['head'] > 0 or o['dropout'] > 0 or o['oversample'] > 1):
            errors.append('multisplit uses no risk in training (only the detached future-risk probe is allowed)')
        if v == 'ours' and not (risk_tokens and getattr(args, 'risk_stats', '')):
            errors.append('ours needs --use_risk_tokens 1 and --risk_stats')
    else:
        errors.append(f'unknown variant {v}')
    if errors:
        raise ValueError('variant check failed: ' + '; '.join(errors))
