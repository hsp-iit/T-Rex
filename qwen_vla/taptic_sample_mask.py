"""Training-sample mask for the TAPTIC loader (USER 16 Dec 2026, deliberate card recordings).

The deliberate card recordings (TAPTIC/credit_card_recovery) contain planned mistakes: the operator aims the card
wrong on purpose (a block at the wallet edge, or a miss), feels it, corrects and inserts. A policy trained on them
as they are could learn to aim wrong. This module removes from the TRAINING samples the frames where the operator
is heading into a planned mistake, and keeps the hit itself, the correction and the insertion.

It is a separate class (USER: keep the base loader unchanged, add a class used only for the card):
SampleMaskTapticDataset subclasses qwen_vla.taptic_dataset.TRexTapticDataset and changes one thing, the list of
training samples. Everything a sample contains (images, touch, actions, weights) comes from the base class.
scripts/midtrain.py uses it only when --taptic_sample_mask is set (launcher: TAPTIC_SAMPLE_MASK=<file>).

Mask file (JSON, written by jobs/cardrec/make_card_mask.py in trex_taptic):
  {"kind": "taptic_sample_mask", "version": 1,
   "source_identity": <identity of the dataset it was made for (taptic.data.Source.identity)>,
   "rule": <text>, "labels": <label file>,
   "spans": {"<episode index>": [[start, end], ...]}}      # file frame indices, end exclusive
A training sample whose current frame t lies in a span is dropped (its action chunk would teach the approach to
the planned mistake). Samples are only removed, never added or changed; validation samples are never masked.
"""
import itertools
import json
from pathlib import Path

import numpy as np

from qwen_vla.taptic_dataset import TRexTapticDataset

KIND, VERSION = 'taptic_sample_mask', 1


def load_sample_mask(path):
    """Read and check a mask file; returns (data, {episode: [(start, end), ...]})."""
    d = json.loads(Path(path).read_text())
    if d.get('kind') != KIND or d.get('version') != VERSION:
        raise ValueError(f'{path}: not a {KIND} v{VERSION} file')
    if not str(d.get('source_identity') or ''):
        raise ValueError(f'{path}: no source_identity')
    spans = {}
    for ep, lst in d['spans'].items():
        out = []
        for s, e in lst:
            s, e = int(s), int(e)
            if s < 0 or e <= s:
                raise ValueError(f'{path}: episode {ep}: invalid span [{s}, {e})')
            out.append((s, e))
        spans[int(ep)] = sorted(out)
    return d, spans


def filter_rows(rows, spans):
    """Drop (episode, frame) rows whose frame lies in a span of that episode. Keeps order and episode grouping.
    Returns (kept rows, per-episode counts of kept rows in order, number dropped)."""
    kept, counts, dropped = [], [], 0
    for ep, grp in itertools.groupby(rows, key=lambda r: r[0]):
        grp = list(grp)
        sp = spans.get(int(ep), ())
        keep = [r for r in grp if not any(s <= r[1] < e for s, e in sp)]
        dropped += len(grp) - len(keep)
        if keep:
            kept.extend(keep)
            counts.append(len(keep))
    return kept, counts, dropped


class SampleMaskTapticDataset(TRexTapticDataset):
    """TRexTapticDataset whose TRAINING samples exclude the frames listed in a mask file (see module docstring)."""

    def __init__(self, config, processor, accelerator, split='train', episode_ids=None, _stats=None):
        path = str(getattr(config, 'taptic_sample_mask', '') or '')
        if not path:
            raise ValueError('SampleMaskTapticDataset needs --taptic_sample_mask')
        self.sample_mask_path = path
        self.sample_mask_data, self.sample_mask_spans = load_sample_mask(path)
        self.sample_mask_report = {}
        super().__init__(config, processor, accelerator, split=split, episode_ids=episode_ids, _stats=_stats)

    def _set_split(self, split):
        super()._set_split(split)
        if split != 'train':
            return
        if self.sample_mask_data['source_identity'] != self.source.identity:
            raise ValueError('sample mask was made for a different dataset '
                             f'({self.sample_mask_data["source_identity"][:16]} vs {self.source.identity[:16]})')
        train = set(map(int, self.scope.index[self.scope.suggested_split == 'train']))
        outside = sorted(set(self.sample_mask_spans) - train)
        if outside:
            raise ValueError(f'sample mask names episodes that are not training episodes here: {outside[:10]}')
        before = len(self._rows)
        self._rows, counts, dropped = filter_rows(self._rows, self.sample_mask_spans)
        self._cum_frames = np.cumsum(counts).astype(np.int64)
        self._num_episodes = len(counts)
        self.sample_mask_report = {'path': self.sample_mask_path, 'rows_before': before, 'rows_after': len(self._rows),
                                   'dropped': dropped, 'episodes_masked': len(self.sample_mask_spans)}
        pr = getattr(self.accelerator, 'print', print)
        pr(f'[taptic_sample_mask] {self.sample_mask_path}: {dropped} of {before} training samples dropped '
           f'({100. * dropped / max(before, 1):.1f}%, {len(self.sample_mask_spans)} episodes with spans)')
