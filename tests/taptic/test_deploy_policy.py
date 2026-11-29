"""Deployment wrapper (scripts/taptic/deploy/taptic_policy.py): pieces that run without a checkpoint or GPU."""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts/taptic/deploy'))
import taptic_policy as tp  # noqa: E402


def test_command_differences_in_physical_units():
    from scipy.spatial.transform import Rotation as Rot
    a = np.zeros((2, 16, 18))
    a[..., 3:6] = Rot.from_euler('x', 180, degrees=True).as_rotvec()
    b = a.copy()
    pos, rot, fin = tp._pos_rot_fingers(a, b)
    assert np.allclose(pos, 0) and np.allclose(rot, 0) and np.allclose(fin, 0)
    b[..., 0] += 0.003                                                    # 3 mm along x
    b[..., 3:6] = (Rot.from_rotvec(a[0, 0, 3:6]) * Rot.from_euler('z', 2, degrees=True)).as_rotvec()
    b[..., 6:] += np.radians(1.5)
    pos, rot, fin = tp._pos_rot_fingers(a, b)
    assert np.allclose(pos, 3) and np.allclose(rot, 2) and np.allclose(fin, 1.5)


def test_selftest_limits_and_cli_parse(monkeypatch):
    assert set(tp.SELFTEST_LIMITS) == {'pos_mm_mean', 'pos_mm_max', 'rot_deg_mean', 'fingers_deg_mean'}
    seen = {}
    monkeypatch.setattr(tp, 'selftest', lambda a: seen.update(vars(a)))
    monkeypatch.setattr(sys, 'argv', ['taptic_policy.py', 'selftest', '--ckpt', 'c', '--vqvae', 'v',
                                      '--model_path', 'm', '--data', 'd.npz'])
    tp.main()
    assert (seen['cmd'], seen['ckpt'], seen['data'], seen['device'], seen['caption']) == \
        ('selftest', 'c', 'd.npz', 'cuda', '')


def test_missing_checkpoint_files_are_reported(tmp_path):
    pytest.importorskip('torch')
    with pytest.raises(FileNotFoundError):
        tp.TapticPolicy(tmp_path, tmp_path / 'vq.pt', tmp_path / 'qwen', caption='x', device='cpu')
