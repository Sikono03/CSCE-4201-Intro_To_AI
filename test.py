import json, sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from landmarks import normalize, resample, SEQ_LEN, FEATURES, N_LANDMARKS


def fake_raw():
    raw = np.random.rand(N_LANDMARKS, 3).astype(np.float32) + 0.1
    raw[11] = [0.4, 0.5, 0]; raw[12] = [0.6, 0.5, 0]
    return raw


def test_normalize_shape_and_centering():
    out = normalize(fake_raw()).reshape(-1, 3)
    assert out.shape == (N_LANDMARKS, 3)
    assert np.allclose((out[11] + out[12]) / 2, 0, atol=1e-5)
    assert np.isclose(np.linalg.norm(out[11, :2] - out[12, :2]), 1.0, atol=1e-5)


def test_normalize_keeps_missing_hands_zero():
    raw = fake_raw(); raw[33:] = 0
    out = normalize(raw).reshape(-1, 3)
    assert not out[33:].any()


def test_normalize_empty_frame():
    assert not normalize(np.zeros((N_LANDMARKS, 3))).any()


@pytest.mark.parametrize("n", [1, 10, 30, 200])
def test_resample_length(n):
    assert resample(np.random.rand(n, FEATURES)).shape == (SEQ_LEN, FEATURES)


def test_processed_data_consistent():
    p = Path("data/processed")
    if not (p / "train_X.npy").exists():
        pytest.skip("run extract_landmarks.py first")
    n_classes = len(json.load(open("data/labels.json")))
    for s in ["train", "val", "test"]:
        if not (p / f"{s}_X.npy").exists():
            continue
        X, y = np.load(p / f"{s}_X.npy"), np.load(p / f"{s}_y.npy")
        assert X.shape[1:] == (SEQ_LEN, FEATURES) and len(X) == len(y)
        assert not np.isnan(X).any() and y.max() < n_classes