import json

import numpy as np
import pytest

import demo_models
from landmarks import extract_video, process_frame
from webcam import check_camera, parse_args


def research_run(tmp_path, monkeypatch):
    labels = tmp_path / "research" / "labels_citizen.json"
    labels.parent.mkdir()
    labels.write_text('["HELLO", "NO", "SORRY", "THANKYOU", "YES"]')
    run = tmp_path / "run"
    run.mkdir()
    model = run / "hand_bilstm.keras"
    model.write_bytes(b"test fixture")
    model.with_suffix(".labels.json").write_bytes(labels.read_bytes())
    (run / "selection.json").write_text(json.dumps({
        "winner": model.stem, "model_sha256": demo_models.sha256(model),
        "labels_sha256": demo_models.sha256(labels),
    }))
    monkeypatch.setattr(demo_models, "ROOT", tmp_path)
    return run, model


def test_improved_preset_validates_checkpoint_and_label_order(tmp_path, monkeypatch):
    run, model = research_run(tmp_path, monkeypatch)
    preset = demo_models.resolve_preset("improved", run)
    assert preset.checkpoint == model
    assert preset.title == "ASL Citizen BiLSTM (5 classes)"
    model.with_suffix(".labels.json").write_text('["NO", "HELLO", "SORRY", "THANKYOU", "YES"]')
    with pytest.raises(ValueError, match="label order"):
        demo_models.resolve_preset("improved", run)


def test_improved_preset_rejects_unmatched_weights(tmp_path, monkeypatch):
    run, model = research_run(tmp_path, monkeypatch)
    model.write_bytes(b"different checkpoint")
    with pytest.raises(ValueError, match="SHA-256"):
        demo_models.resolve_preset("improved", run)


def test_improved_preset_has_actionable_missing_run_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="docs/demo_guide.md"):
        demo_models.resolve_preset("improved", tmp_path)


def test_expanded_preset_loads_its_frozen_operating_point(tmp_path, monkeypatch):
    run, checkpoint = research_run(tmp_path, monkeypatch)
    labels = tmp_path / "research" / "labels_vocabulary.json"
    labels.write_text('["ME", "WANT1", "WATER"]')
    checkpoint.with_suffix(".labels.json").write_bytes(labels.read_bytes())
    model_digest = demo_models.sha256(checkpoint)
    (run / "selection.json").write_text(json.dumps({
        "winner": checkpoint.stem, "model_sha256": model_digest, "labels_sha256": demo_models.sha256(labels),
    }))
    operating = run / "operating_point.json"
    settings = {"threshold": 0.95, "agreement": 2, "min_frames": 6, "stride": 2}
    operating.write_text(json.dumps({"model_sha256": model_digest, "winner": {"settings": settings}}))
    profile = demo_models.resolve_preset("expanded", run)
    assert profile.labels == labels and profile.segment_settings == settings
    operating.write_text(json.dumps({"model_sha256": "another model", "winner": {"settings": settings}}))
    with pytest.raises(ValueError, match="does not match"):
        demo_models.resolve_preset("expanded", run)


@pytest.mark.parametrize("arguments", [
    ["--preset", "improved", "--labels", "data/labels.json"],
    ["--preset", "original", "--model", "model.keras"],
    ["--preset", "original", "--run-dir", "somewhere"],
    ["--check-camera", "--video", "file.mp4"],
])
def test_parser_rejects_ambiguous_choices(arguments):
    with pytest.raises(SystemExit) as error:
        parse_args(arguments)
    assert error.value.code == 2


def test_legacy_model_switch_and_original_preset(monkeypatch, tmp_path):
    assert parse_args(["--model", "model.keras"])[1].model == "model.keras"
    monkeypatch.chdir(tmp_path)
    assert demo_models.resolve_preset("original").checkpoint.is_file()


@pytest.mark.parametrize("success", [True, False])
def test_camera_probe_releases_camera(monkeypatch, success):
    class Capture:
        released = False

        def isOpened(self):
            return True

        def read(self):
            return success, np.zeros((32, 24, 3), dtype=np.uint8) if success else None

        def release(self):
            self.released = True

    capture = Capture()
    monkeypatch.setattr("webcam.cv2.VideoCapture", lambda _: capture)
    if success:
        check_camera(0)
    else:
        with pytest.raises(RuntimeError, match="Camera permissions"):
            check_camera(0)
    assert capture.released


def test_offline_and_live_use_same_landmark_preprocessing(monkeypatch):
    from types import SimpleNamespace

    def group(count):
        points = [SimpleNamespace(x=i / 100., y=0.5, z=0.1) for i in range(count)]
        return SimpleNamespace(landmark=points)

    tracker = SimpleNamespace(process=lambda frame: SimpleNamespace(
        pose_landmarks=group(33), left_hand_landmarks=None, right_hand_landmarks=group(21)))
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    class Capture:
        frames = iter([frame] * 30)

        def read(self):
            image = next(self.frames, None)
            return image is not None, image

        def release(self):
            pass

    monkeypatch.setattr("landmarks.cv2.VideoCapture", lambda _: Capture())
    offline = extract_video("fixture.mp4", tracker)
    live = np.stack([process_frame(frame, tracker)[1] for _ in range(30)])
    np.testing.assert_array_equal(offline, live)
    assert not np.any(offline[:, 99:162])
    assert np.any(offline[:, 162:])
