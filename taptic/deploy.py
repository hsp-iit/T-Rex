"""Deployment-side pieces shared by the TAPTIC inference server and its tests.

Everything that turns robot data into model inputs, and model outputs into
robot commands, is defined here ONCE and checked against the training loader
(tests/taptic/test_deploy.py):

  * load_policy()        checkpoint dir -> model, processor, contract (training_args.json,
                         stats_data.json, embedded VQ-VAE force statistics)
  * build_context()      fixed + wrist camera frames and the caption -> latent context
                         (slow embeds, FLARE queries, wrist embeds, M-RoPE positions)
  * tactile_inputs()     native force/joint stream at a tick F -> the exact tactile
                         tensors of qwen_vla/taptic_dataset.py (current force tokens or
                         the long spread history, raw VQ-VAE window, validity)
  * denormalize_chunk()  normalized [16, 21] -> delta-base chunk (either stored schema)
  * absolute_commands()  delta-base chunk + measured pose at S -> Panda EE (gripper_down
                         rotvec) + 12 absolute XHand targets, as recorded in the dataset
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import PIL.Image
import torch

from .actions import reconstruct_chunk
from .data import denormalize
from .force_history import history_at, spread_history_at

DEFAULT_IMAGE_SIZE = (384, 288)          # scripts/midtrain_taptic*.sh --image_size
SLOT_PERIOD_NS = 100_000_000             # recorded chunk: 10 Hz slots from the slow tick S


class PolicyContract:
    """What the checkpoint says about its own inputs (training_args.json)."""

    def __init__(self, ta: dict, stats_data: dict, image_size=None):
        self.ta, self.stats_data = ta, stats_data
        if ta.get('data_format') != 'taptic':
            raise ValueError('not a TAPTIC checkpoint (training_args.json data_format != taptic)')
        if ta.get('taptic_tactile_input') != 'sdk_force':
            raise ValueError('the TAPTIC server supports sdk_force checkpoints only')
        self.action_stats = stats_data['taptic']['action']
        saved = ta.get('image_size')
        if image_size is not None and saved is not None and tuple(image_size) != tuple(saved):
            raise ValueError(f'--image_size {tuple(image_size)} differs from the training size {tuple(saved)}')
        self.image_size = tuple(image_size or saved or DEFAULT_IMAGE_SIZE)
        self.image_size_recorded = saved is not None
        self.hist_span_ms = float(ta.get('tactile_history_span_ms', 0.) or 0.)
        self.hist_points = int(ta.get('tactile_history_points', 8)) if self.hist_span_ms > 0 else 0
        self.tacf6_dim = int(ta.get('tacf6_dim', 3))
        if self.tacf6_dim != (3 * self.hist_points if self.hist_points else 3):
            raise ValueError('tacf6_dim does not match the recorded force-history layout')
        self.stale_ms = float(ta.get('tactile_stale_ms', 50.))
        self.gap_ms = float(ta.get('tactile_gap_ms', 50.))
        self.delays_ms = tuple(ta.get('tactile_delay_ms', [0]))
        self.use_risk_tokens = bool(ta.get('use_risk_tokens', 0))
        self.risk_definition = ta.get('risk_definition')
        self.risk_stats_sha256 = ta.get('risk_stats_sha256')
        self.split_mode = ta.get('cascaded_split_mode', 'fixed')
        self.splits = tuple(ta.get('cascaded_splits', [.2, .4, .6]))
        self.split_step = int(ta.get('cascaded_split_step', 6))
        self.variant = ta.get('variant', '')

    @property
    def max_trained_delay_ms(self):
        return max(self.delays_ms)

    def summary(self):
        return {'variant': self.variant, 'image_size': list(self.image_size),
                'image_size_recorded_in_checkpoint': self.image_size_recorded,
                'tactile_history': {'span_ms': self.hist_span_ms, 'points': self.hist_points},
                'tacf6_dim': self.tacf6_dim, 'delays_ms': list(self.delays_ms),
                'use_risk_tokens': self.use_risk_tokens, 'split_mode': self.split_mode,
                'splits': list(self.splits), 'split_step': self.split_step,
                'action_normalization': self.stats_data['taptic'].get('normalization'),
                'risk_definition': self.risk_definition}


def sha256_file(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_policy(ckpt_dir, base_model_path='', device='cuda', image_size=None, dtype=torch.bfloat16, log=print):
    """Build the model exactly as recorded in training_args.json and load model.pt
    through the architecture contract (risk weights are never silently dropped)."""
    from transformers import AutoProcessor
    from qwen_vla import Qwen3VLVLAModel
    from qwen_vla.contract import architecture_from_training_args, load_with_contract
    ckpt = Path(ckpt_dir)
    ta = json.loads((ckpt / 'training_args.json').read_text())
    stats_data = json.loads((ckpt / 'stats_data.json').read_text())
    contract = PolicyContract(ta, stats_data, image_size)
    base = base_model_path or ta['model_path']
    proc_dir = ckpt / 'processor'
    processor = AutoProcessor.from_pretrained(str(proc_dir if proc_dir.is_dir() else base), trust_remote_code=True)
    model = Qwen3VLVLAModel.from_pretrained_qwen3vl(
        pretrained_path=base, action_dim=ta['action_dim'], action_chunk=ta['action_chunk'],
        tacf6_dim=contract.tacf6_dim, use_tactile_deform=bool(ta.get('use_tactile_deform', 0)),
        use_robot_state=bool(ta.get('use_robot_state', 0)), torch_dtype=dtype,
        tactile_intermediate_size=(ta.get('tactile_intermediate_size') or None),
        n_flare_tokens_per_frame=ta['n_flare_tokens_per_frame'] if ta.get('use_flare') else 0,
        n_flare_steps=ta['n_flare_steps'] if ta.get('use_flare') else 0,
        flare_layer_index=ta.get('flare_layer_index', -1),
        use_tactile_code=bool(ta.get('use_tactile_code', 0)),
        vqvae_codebook_size=ta.get('vqvae_codebook_size', 64),
        use_tactile_vqvae=bool(ta.get('use_tactile_vqvae', 0)), vqvae_config=ta.get('vqvae_config'),
        use_risk_tokens=bool(ta.get('use_risk_tokens', 0)), risk_n_frequencies=ta.get('risk_n_frequencies', 8),
        risk_future_head=float(ta.get('risk_future_head_weight', 0.)) > 0,
        risk_future_probe=bool(ta.get('risk_future_probe', 0)))
    sd = torch.load(ckpt / 'model.pt', map_location='cpu')
    sd = sd.get('state_dict', sd)
    report = load_with_contract(model, sd, architecture_from_training_args(ta), log=log)
    bad = [k for k in report['missing'] if not k.startswith('visual.')]
    if bad or report['unexpected'] or report['shape_mismatch_skipped']:
        raise ValueError(f'checkpoint does not match the rebuilt model: missing {bad[:5]}, '
                         f'unexpected {report["unexpected"][:5]}, shape {report["shape_mismatch_skipped"][:5]}')
    model = model.to(device=device, dtype=dtype).eval()
    if getattr(model, 'tactile_vqvae', None) is not None:      # codes computed in fp32, as in training
        model.tactile_vqvae.float().eval()
        for b in ('tacf6_vqvae_min', 'tacf6_vqvae_max'):
            setattr(model, b, getattr(model, b).float())
    return model, processor, contract


def force_stats_from_model(model):
    """The force normalization the loader used (VQ-VAE train-only stats, baked in model.pt)."""
    from tactile_vqvae.data.stats import TacF6Stats
    if getattr(model, 'tacf6_vqvae_min', None) is None:
        raise ValueError('model carries no embedded VQ-VAE force statistics')
    return TacF6Stats(model.tacf6_vqvae_min.float().cpu().numpy(), model.tacf6_vqvae_max.float().cpu().numpy(),
                      model.tacf6_vqvae_mask.cpu().numpy().astype(bool))


def _pil(rgb, size):
    img = rgb if isinstance(rgb, PIL.Image.Image) else PIL.Image.fromarray(np.asarray(rgb, np.uint8))
    return img.convert('RGB').resize(size, PIL.Image.Resampling.LANCZOS)


@torch.no_grad()
def build_context(model, processor, head_rgb, wrist_rgb, caption, image_size, device):
    """Same prompt and token split as the training collate + cascaded_losses():
    [fixed-camera image, caption, wrist image] -> slow (latent) / fast (wrist) embeds."""
    from qwen_vla import extend_position_ids_for_flare, split_slow_fast_embeds
    imgs = [_pil(head_rgb, image_size), _pil(wrist_rgb, image_size)]
    content = [{"type": "image"}, {"type": "text", "text": caption}, {"type": "image"}]
    text = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True)
    inp = processor(text=text, images=imgs, return_tensors="pt", padding=False)
    ids, attn = inp.input_ids.to(device), inp.attention_mask.to(device)
    thw = inp.image_grid_thw.to(device)
    emb = model.prepare_inputs_embeds(ids, inp.pixel_values.to(device, dtype=torch.bfloat16), thw)
    merge = getattr(model.visual, 'spatial_merge_size', 2)
    n_slow = int(thw[0, 0] * (thw[0, 1] // merge) * (thw[0, 2] // merge))
    slow, fast = split_slow_fast_embeds(emb, ids, model.image_token_id, n_slow)
    pos, _ = model.get_rope_index(input_ids=ids, image_grid_thw=thw, attention_mask=attn)
    pos = pos[:, :, :slow.shape[1]]
    if model.n_flare_tokens > 0:
        slow = torch.cat([slow, model.flare_queries.to(device=slow.device, dtype=slow.dtype)], dim=1)
        pos = extend_position_ids_for_flare(pos, model.n_flare_tokens)
    return {'inputs_embeds': slow, 'position_ids': pos, 'fast_embeds': fast,
            'attention_mask': torch.ones(1, slow.shape[1], dtype=attn.dtype, device=device)}


def tactile_inputs(track, tick_ns, contract: PolicyContract, force_stats, vq_window=16):
    """Tactile tensors at tick F, identical to TRexTapticDataset.__getitem__ (sdk_force):
    tactile_f6 [5, tacf6_dim] normalized (zeros when not valid), raw VQ window
    [W, 5, 3] ending at the latest read available by F (zeros when not valid)."""
    stale_ns = int(contract.stale_ms * 1e6)
    if track is None or not len(track['read_ns']):
        hist, valid, n_real, age = np.zeros((vq_window, 5, 3), np.float32), False, 0, -1
    else:
        hist, valid, n_real, age = history_at(track, int(tick_ns), vq_window, stale_ns)
    cur = force_stats.normalize(hist[-1]).astype(np.float32) if valid else np.zeros((5, 3), np.float32)
    if contract.hist_points:
        cur = np.zeros((5, 3 * contract.hist_points), np.float32)
        if valid:
            long_hist, ok, _ = spread_history_at(track, int(tick_ns), int(round(contract.hist_span_ms * 1e6)),
                                                 contract.hist_points, stale_ns)
            if not ok:
                raise RuntimeError('long force history invalid at a valid tick')
            cur = force_stats.normalize(long_hist).astype(np.float32).transpose(1, 0, 2).reshape(5, -1)
    return {'tactile_f6': cur, 'tactile_f6_history': hist.astype(np.float32), 'valid': bool(valid),
            'n_real': int(n_real), 'age_ns': int(age)}


def denormalize_chunk(norm_chunk, contract: PolicyContract):
    return denormalize(np.asarray(norm_chunk, np.float32), contract.action_stats)


def absolute_commands(chunk21, ref_position, ref_rotvec_gd):
    """[16, 21] delta-base chunk -> [16, 18]: ee.x/y/z (m), ee.wx/wy/wz (gripper_down rotvec),
    12 XHand targets (rad) -- the dataset's action layout. ref_* = MEASURED pose at S."""
    return reconstruct_chunk(np.asarray(chunk21, np.float64), np.asarray(ref_position, np.float64),
                             np.asarray(ref_rotvec_gd, np.float64))


def slot_times(slow_ns, n_chunk=16):
    return int(slow_ns) + SLOT_PERIOD_NS * np.arange(n_chunk, dtype=np.int64)
