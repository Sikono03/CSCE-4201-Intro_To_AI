import numpy as np
import pytest

import paused_data
from paused_data import Recording
from paused_recognition import (
    REJECT, AdaptedRecognition, PauseBuffer, PausedRecognition, PausedStream, available_hands, windows, word_decision,
)
from predict import Prediction
from unified_recognition import Expert


def vector(hand=True, *, marker=0.1):
    points = np.zeros((75, 3), dtype=np.float32)
    points[11:13, 0] = [-0.5, 0.5]
    points[23:25, 1] = 1.2
    points[0, 2] = marker
    if hand:
        points[33:54, 0] = 0.3
        points[42, 1] = 0.3
    return points.reshape(225)


def test_pause_buffer_retains_complete_motion_and_bridges_tracking_gaps():
    buffer = PauseBuffer(release=4, minimum=6, context=2)
    for marker in (0.1, 0.2, 0.3):
        assert buffer.push(vector(False, marker=marker)) is None
    for i in range(45):
        assert buffer.push(vector(marker=(i + 4) / 10)) is None
        if i == 12:
            assert buffer.push(vector(False)) is None
    for _ in range(3):
        assert buffer.push(vector(False)) is None
    span = buffer.push(vector(False))
    assert span.active_frames == 45
    assert span.frames[0, 2] == np.float32(0.2)
    assert span.frames[-3, 2] == np.float32(4.8)
    assert not buffer.frames
    full, = windows(span.frames, "whole")
    tail, = windows(span.frames, "tail26")
    assert full[0, 2] == np.float32(0.2)
    assert tail[0, 2] > 2


def test_low_hips_are_neutral_only_when_pose_is_observed():
    frame = vector().reshape(75, 3)
    frame[33:54, 1] += 1.25
    assert available_hands(frame.flatten())
    assert not available_hands(frame.flatten(), rest=True)
    frame[23:25] = 0
    assert available_hands(frame.flatten(), rest=True)


def test_pause_buffer_drops_short_false_onsets():
    buffer = PauseBuffer(release=4, minimum=6)
    for _ in range(4):
        assert buffer.push(vector()) is None
    for _ in range(8):
        assert buffer.push(np.zeros(225, np.float32)) is None
    assert not buffer.frames


class Predictor:
    def __init__(self, accepted=True):
        self.accepted = accepted
        self.calls = []

    def predict(self, x):
        self.calls.append(len(x))
        return Prediction("WATER" if self.accepted else None, "WATER", .70)


def stream_input(stream, manual=False):
    active = [stream.update(vector(), manual) for _ in range(36)]
    rest = [stream.update(np.zeros(225, np.float32), manual) for _ in range(8)]
    return [item for item in active + rest if item]


def test_auto_repeats_are_separated_by_neutral_and_make_one_call_per_sign():
    expert = Predictor()
    stream = PausedStream(expert)
    assert stream_input(stream) == ["WATER"]
    assert stream_input(stream) == ["WATER"]
    assert expert.calls == [36, 36]
    assert stream.finish() is None


def test_manual_confirmation_can_approve_a_borderline_closed_sign_once():
    stream = PausedStream(Predictor(accepted=False))
    assert stream_input(stream, manual=True) == []
    assert stream.ready
    assert stream.confirm() == "WATER"
    assert stream.confirm() is None
    assert stream_input(stream) == []


def test_competing_words_abstain_when_reliability_is_close():
    tied = word_decision([("WATER", .70), ("HELLO", .66)], .5, .08)
    assert tied.sign is None and tied.candidate == "WATER"
    assert word_decision([("WATER", .70), ("HELLO", .66)], .5, .03).sign == "WATER"


class FixedWords:
    labels = ("WATER", "GO")

    def probabilities(self, x):
        return np.tile([.6, .4], (len(x), 1))


class ForbiddenLetter:
    labels = ("C",)

    def predict(self, *_):
        raise AssertionError("A validated word must bypass the letter fallback")


def test_word_route_does_not_let_the_legacy_letter_model_veto_a_valid_word():
    words = Expert("vocabulary", FixedWords(), "words")
    letter = Expert("original", ForbiddenLetter(), "letters")
    profile = {"routing": {"view": "dual", "cutoff": .5, "gap": .1},
               "calibration": {"vocabulary": {"weights": [0.] * 8, "bias": 3}}}
    engine = PausedRecognition([words], letter, profile)
    assert engine.predict(np.stack([vector()] * 40)).sign == "WATER"


def test_explicit_unknown_output_does_not_fall_through_to_a_letter():
    class UnknownModel:
        labels = (REJECT, "WATER")

        def predict(self, *_):
            return Prediction(REJECT, REJECT, .92)

    engine = AdaptedRecognition(UnknownModel(), Expert("original", ForbiddenLetter(), "letters"), "xyz", .65)
    assert engine.predict(np.stack([vector()] * 40)).candidate == ""


def test_popsign_partitions_reject_a_signer_shared_under_two_archive_names():
    from paused_adaptation import check_independence

    first = Recording("GO", "gtsignstudy4a.8001", "popsign", "hash-one", 30, np.stack([vector()]))
    synonym = Recording("WATER", "4a.8001", "popsign", "hash-two", 30, np.stack([vector()]))
    with pytest.raises(ValueError, match="overlap"):
        check_independence(([first], [synonym]))


def test_bounded_tracking_reuses_observations_at_the_original_timestamps(monkeypatch, tmp_path):
    from contextlib import nullcontext

    class Video:
        def __init__(self):
            self.frame = -1
            self.released = False

        def isOpened(self):
            return True

        def get(self, _):
            return 30.

        def grab(self):
            self.frame += 1
            return self.frame < 7

        def retrieve(self):
            return True, np.full((2, 2, 3), self.frame, np.uint8)

        def release(self):
            self.released = True

    capture = Video()
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"fixture")
    calls = []

    def landmarks(frame, _):
        value = float(frame[0, 0, 0])
        calls.append(value)
        return None, vector(marker=value)

    monkeypatch.setattr(paused_data.cv2, "VideoCapture", lambda _: capture)
    monkeypatch.setattr(paused_data, "make_holistic", nullcontext)
    monkeypatch.setattr(paused_data, "process_frame", landmarks)
    result = paused_data.decode_recording((source, "GO", "signer", "popsign"), tracking_fps=10)
    assert calls == [0, 3, 6]
    assert result.frames[:, 2].tolist() == [0, 0, 0, 3, 3, 3, 6]
    assert result.fps == 30 and capture.released
