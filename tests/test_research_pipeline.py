"""Checks for disjoint partitions and webcam-compatible research models."""

import numpy as np
import pytest

from citizen_subset import select_rows, SPLITS
from nlp_interface import render_signs
from predict import LiveRecognition, Predictor
from recording_manifest import make_manifest
from research_data import validate_groups
from research_experiment import signer_bootstrap
from research_models import CANDIDATES, hand_motion_features, make_model
from tensorflow import keras


def partitions():
    return {split: [{"path": f"{split}/{label}.mp4", "label": label, "signer": split,
                     "video_sha256": f"{split}:{label}", "recording": f"{split}:{label}"}
                    for label in ("A", "B")] for split in SPLITS}


@pytest.mark.parametrize("key", ["signer", "video_sha256", "path", "recording", "landmark_sha256"])
def test_group_audit_rejects_cross_split_overlap(key):
    splits = partitions()
    splits["train"][0].setdefault(key, "shared")
    splits["test"][1][key] = splits["train"][0][key]
    with pytest.raises(ValueError, match=f"Cross-split {key} overlap"):
        validate_groups(splits)


def test_recording_manifest_requires_all_labels_in_each_partition():
    rows = [{**row, "split": split} for split, group in partitions().items() for row in group]
    assert len(make_manifest(rows, ["A", "B"])["splits"]["test"]) == 2
    rows.pop()
    with pytest.raises(ValueError, match="missing"):
        make_manifest(rows, ["A", "B"])


def test_catalog_selection_balances_signers_before_repeating_and_is_deterministic():
    data = {split: [{"Participant ID": f"{split}-{signer}", "Gloss": "HELLO",
                    "Video file": f"{split}-{signer}-{i}.mp4"}
                   for signer in range(3) for i in range(2)] for split in SPLITS}
    limits = dict.fromkeys(SPLITS, 3)
    selection = select_rows(data, ("HELLO",), limits)
    assert selection == select_rows(data, ("HELLO",), limits)
    assert all(len({row["signer"] for row in rows}) == 3 for rows in selection.values())
    data["test"][0]["Participant ID"] = data["train"][0]["Participant ID"]
    with pytest.raises(ValueError, match="overlap"):
        select_rows(data, ("HELLO",), limits)


def test_wrist_features_preserve_absence_and_ignore_appearance_jump():
    x = np.zeros((1, 30, 225), dtype=np.float32)
    hand = x.reshape(1, 30, 75, 3)[0, 1:4, 33:54, :]
    hand[:, :, 0] = 0.4
    hand[:, 9, 1] = 0.2
    hand[1:, :, 0] += 0.1
    features = np.asarray(hand_motion_features(x))
    assert features.shape == (1, 30, 179)
    assert np.all(features[0, [0, 4]] == 0)
    assert np.allclose(features[0, 1:4, 39:102], features[0, 1, 39:102])
    assert np.allclose(features[0, 1:4, 105], [0., 0.1, 0.])


def test_research_model_round_trips_and_works_in_live_gloss_handoff(tmp_path):
    model = make_model(2, CANDIDATES["hand_bilstm"])
    weights, bias = model.layers[-1].get_weights()
    model.layers[-1].set_weights([np.zeros_like(weights), np.array([4., 0.], dtype=bias.dtype)])
    path = tmp_path / "model.keras"
    model.save(path)
    predictor = Predictor(keras.models.load_model(path, compile=False), ["HELLO", "YES"])
    live = LiveRecognition(predictor, smoothing=2, stride=1)
    for _ in range(34):
        live.update(np.ones(225, dtype=np.float32), True)
    text = render_signs(live.signs, lambda signs: "Hello!" if signs == ["HELLO"] else "")
    assert text.signs == ("HELLO",)
    assert text.refined_english == "Hello!"


def test_bootstrap_resamples_signers_as_groups():
    correct = np.array([True, True, False])
    result = signer_bootstrap(correct, correct, ["signer-1", "signer-1", "signer-2"])
    assert result["signers"] == 2
    assert result["accuracy_interval_95"] == [0., 1.]
    assert result["accuracy_difference_vs_centroid_interval_95"] == [0., 0.]
