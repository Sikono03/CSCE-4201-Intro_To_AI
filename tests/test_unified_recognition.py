import numpy as np

from predict import Prediction
from sentence_rules import refine
from unified_recognition import Expert, RoutedRecognition, SignDraft, SignStream, movement


def frames(number=30):
    points = np.zeros((number, 75, 3), dtype=np.float32)
    points[:, 33:54, 0] = 0.4
    points[:, 42, 1] = 0.3
    return points.reshape(number, 225)


class Model:
    def __init__(self, labels, scores):
        self.labels = labels
        self.scores = scores

    def probabilities(self, windows):
        return np.tile(self.scores, (len(windows), 1))


def calibrator(bias):
    return {"weights": [0.0] * 7, "bias": bias}


def test_router_uses_evidence_instead_of_maximum_raw_softmax():
    letter = Expert("original", Model(("C", "HELLO"), (0.99, 0.01)), "letter")
    word = Expert("vocabulary", Model(("ME", "YOU"), (0.60, 0.40)), "word")
    recognizer = RoutedRecognition([letter, word], {"original": calibrator(-2), "vocabulary": calibrator(2)}, 0.5)
    assert recognizer.predict(frames()).sign == "ME"


def test_equally_credible_experts_abstain_and_bimanual_window_rejects_letter():
    letter_expert = Expert("original", Model(("C", "HELLO"), (0.90, 0.10)), "letter")
    word_expert = Expert("vocabulary", Model(("ME", "YOU"), (0.70, 0.30)), "word")
    calib = {"original": calibrator(2), "vocabulary": calibrator(2)}
    router = RoutedRecognition([letter_expert, word_expert], calib, 0.5)
    assert router.predict(frames()).sign is None
    bimanual = frames()
    bimanual[:, 162:225] = bimanual[:, 99:162]
    assert movement(bimanual)[2] == 1.0
    assert router.predict(bimanual).sign == "ME"


def test_static_letter_gate_rejects_large_wrist_travel():
    expert = Expert("original", Model(("C", "HELLO"), (0.99, 0.01)), "letter")
    router = RoutedRecognition([expert], {"original": calibrator(3)}, 0.5)
    good = frames()
    assert router.predict(good).sign == "C"
    moving = good.copy()
    moving[:, 99:162:3] += np.linspace(0, 2, len(moving))[:, None]
    assert movement(moving)[0] > 0.4
    assert router.predict(moving).sign is None


class VisibleOnly:
    def predict(self, window):
        token = "C" if np.any(window[:, 99:] != 0) else None
        return Prediction(token, token or "", 0.8 if token else 0.0)


def test_stream_repeats_only_after_a_neutral_period():
    stream = SignStream(VisibleOnly(), step=3)
    first = [word for frame in frames(60) if (word := stream.update(frame))]
    short_dropout = np.zeros((3, 225), np.float32)
    middle = [word for frame in short_dropout if (word := stream.update(frame))]
    continued = [word for frame in frames(20) if (word := stream.update(frame))]
    pause = [word for frame in np.zeros((8, 225), np.float32) if (word := stream.update(frame))]
    repeated = [word for frame in frames(24) if (word := stream.update(frame))]
    assert first == repeated == ["C"]
    assert not middle and not continued and not pause


def test_manual_confirm_is_explicit_and_produces_one_token():
    stream = SignStream(VisibleOnly(), step=3)
    for frame in frames(24):
        assert stream.update(frame, manual=True) is None
    assert stream.ready
    for frame in np.zeros((7, 225), np.float32):
        assert stream.update(frame, manual=True) is None
    assert stream.confirm() == "C"
    assert stream.confirm() is None


def test_draft_keeps_order_repeats_boundaries_and_local_grammar():
    draft = SignDraft()
    for token in ["C", "A", "B", "|", "A", "A", "ME", "WANT1", "WATER"]:
        draft.append(token)
    assert draft.tokens[3] == "|"
    assert draft.words == ["CAB", "AA", "ME", "WANT1", "WATER"]
    draft.clear()
    for token in ["ME", "NOTUNDERSTAND"]:
        draft.append(token)
    assert draft.finalize(refine) == "I do not understand."
    draft.undo()
    assert draft.english is None
    draft.clear()
    draft.append("I")
    assert draft.finalize(refine) == "I"


def test_classifier_window_waits_for_actual_landmarks():
    recognizer = RoutedRecognition([Expert("original", Model(("C", "HELLO"), (0.99, 0.01)), "letter")],
                                  {"original": calibrator(3)}, 0.5)
    assert recognizer.predict(np.zeros((30, 225), np.float32)).sign is None
