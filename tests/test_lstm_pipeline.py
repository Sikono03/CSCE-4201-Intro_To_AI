"""Synthetic fixtures exercise software behavior only."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

import dataset
from dataset import audit, load_labels, load_split, prepare
from evaluate_model import centroid_predictions, score
from landmarks import FEATURES, SEQ_LEN
from nlp_interface import render_signs
from predict import LiveRecognition, Predictor, classify
from train_model import augment_training, build_model

ROOT = Path(__file__).resolve().parents[1]


def save_split(path, x, y):
    np.save(path / "train_X.npy", x)
    np.save(path / "train_y.npy", y)


def test_inherited_audit_detects_leakage_and_empty_recordings():
    labels = load_labels(ROOT / "data/labels.json")
    report = audit(ROOT / "data/processed", labels, inherited=True)
    assert len(report["shared_recordings"]) == 14
    assert report["splits"]["test"]["empty_recordings"] == ["F_clip2"]
    assert all(value == 1 for value in report["splits"]["train"]["class_counts"].values())


@pytest.mark.parametrize("problem", ["shape", "nan", "empty", "label", "dtype"])
def test_loader_rejects_invalid_input(tmp_path, problem):
    x = np.ones((1, SEQ_LEN, FEATURES), dtype=np.float32)
    y = np.array([0])
    if problem == "shape":
        x = x[..., :-1]
    elif problem == "nan":
        x[0, 0, 0] = np.nan
    elif problem == "empty":
        x.fill(0)
    elif problem == "label":
        y[0] = 2
    else:
        y = y.astype(float)
    save_split(tmp_path, x, y)
    with pytest.raises(ValueError):
        load_split(tmp_path, "train", ["A", "B"])


def test_mapping_uses_json_position(tmp_path):
    file = tmp_path / "labels.json"
    file.write_text('["B", "A"]')
    assert load_labels(file) == ["B", "A"]
    file.write_text('["B", "B"]')
    with pytest.raises(ValueError, match="unique"):
        load_labels(file)


def test_prepare_excludes_duplicate_but_preserves_label_indices(tmp_path, monkeypatch):
    from contextlib import nullcontext

    archive = tmp_path / "clips.zip"
    with ZipFile(archive, "w") as output:
        for name, content in (("A_clip1.avi", b"1"), ("A_clip2.avi", b"1"),
                              ("B_clip1.avi", b"2"), ("B_clip2.avi", b"3")):
            output.writestr(name, content)
    monkeypatch.setattr(dataset, "make_holistic", lambda **_: nullcontext())
    monkeypatch.setattr(dataset, "extract_video",
                        lambda path, _: np.full((SEQ_LEN, FEATURES), int(path.read_bytes()), dtype=np.float32))
    output = tmp_path / "prepared"
    prepare(archive, output, ["A", "B"])
    assert load_split(output, "test", ["A", "B"])[1].tolist() == [1]
    report = audit(output, ["A", "B"])
    assert report["excluded"][0]["identical_to"] == "A_clip1.avi"
    assert report["splits"]["test"]["missing_classes"] == ["A"]
    x, y = load_split(output, "train", ["A", "B"])
    x[0, 0, 0] = 99
    save_split(output, x, y)
    with pytest.raises(ValueError, match="digest mismatch"):
        audit(output, ["A", "B"])


def test_augmentation_is_seeded_and_keeps_missing_hand():
    x = np.ones((1, SEQ_LEN, FEATURES), dtype=np.float32)
    x[..., -63:] = 0
    y = np.array([1])
    augmented_x, augmented_y = augment_training(x, y, 2, 3)
    assert np.array_equal(augmented_x, augment_training(x, y, 2, 3)[0])
    assert np.array_equal(augmented_x[0:1], x)
    assert not augmented_x[..., -63:].any()
    assert augmented_y.tolist() == [1, 1, 1]


def test_saved_model_prediction_and_nlp_round_trip(tmp_path):
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps(["A", "B"]))
    model = build_model(2, units=4)
    model.layers[-1].set_weights([np.zeros((4, 2), dtype=np.float32),
                                  np.array([4, 0], dtype=np.float32)])
    path = tmp_path / "model.keras"
    model.save(path)
    path.with_suffix(".labels.json").write_text(labels.read_text())
    predictor = Predictor.load(path, labels)
    sample = np.ones((SEQ_LEN, FEATURES), dtype=np.float32)
    assert predictor.probabilities(np.stack([sample, sample])).shape == (2, 2)
    result = predictor.predict(sample, 0.9)
    assert result.sign == "A"
    assert predictor.predict(sample, 0.99).sign is None
    with pytest.raises(ValueError, match="finite nonempty"):
        predictor.predict(np.zeros_like(sample))

    def refine(signs):
        signs.clear()
        return "The letter A."

    output = render_signs([result.sign], refine)
    assert (output.signs, output.raw_text, output.refined_english) == (("A",), "A", "The letter A.")
    assert render_signs([result.sign]).refined_english is None
    labels.write_text(json.dumps(["B", "A"]))
    with pytest.raises(ValueError, match="ordering"):
        Predictor.load(path, labels)


def test_buffer_smoothing_dedup_and_rearm():
    class FixedPredictor:
        def predict(self, sequence, threshold):
            assert sequence.shape == (SEQ_LEN, FEATURES)
            return classify([0.9, 0.1], ["A", "B"], threshold)

    live = LiveRecognition(FixedPredictor(), smoothing=2, stride=1, release_frames=2)
    frame = np.ones(FEATURES)
    for _ in range(SEQ_LEN):
        assert live.update(frame, True) is None
    assert live.update(frame, True) == "A"
    assert live.update(frame, True) is None
    for _ in range(2):
        live.update(np.zeros(FEATURES), False)
    assert not live.frames
    for _ in range(SEQ_LEN + 1):
        live.update(frame, True)
    assert live.signs == ["A", "A"]
    live.reset()
    assert not live.signs and live.prediction is None


def test_baseline_and_metrics_include_unsupported_classes():
    x = np.array([np.zeros((2, 5)), np.ones((2, 5))])
    predictions = centroid_predictions(x, np.array([0, 1]), x[:1], 2)
    summary = score(np.array([0]), predictions, ["A", "B"])
    assert summary["accuracy"] == 1
    assert summary["macro_f1"] == 0.5
    assert summary["confusion_matrix"] == [[1, 0], [0, 0]]
