import numpy as np
import pytest

from paused_recognition import REJECT
from precision_recognition import LinearScores, hand_geometry, letter_evidence, motion_geometry, route
from predict import Prediction


SETTINGS = {"letter_cutoff": .7, "letter_gap": .12, "word_lock": .9, "height_limit": .60,
            "wrist_limit": .25, "shape_limit": .34, "focus_cutoff": .55, "focus_rescue": .86, "focus_lock": .73}


def test_wrist_relative_geometry_retains_finger_shape_across_position_and_scale():
    hand = np.random.default_rng(87).normal(size=(1, 21, 3))
    transformed = hand * 1.6 + [2., -1., .7]
    assert np.allclose(hand_geometry(hand), hand_geometry(transformed), atol=2e-6)
    changed = hand.copy()
    changed[:, 8, 1] += .75
    assert not np.allclose(hand_geometry(hand), hand_geometry(changed))


def test_motion_geometry_retains_path_and_ignores_missing_hand_frames():
    hand = np.random.default_rng(15).normal(size=(21, 3)) / 10
    static = np.zeros((15, 225))
    static[:, 99:162] = hand.ravel()
    moving = static.copy()
    moving[:, 100:162:3] += np.linspace(0, .55, len(moving))[:, None]
    assert not np.allclose(motion_geometry(static), motion_geometry(moving))
    assert motion_geometry(np.zeros_like(static)) is None


def test_letter_evidence_allows_resting_hand_and_vetoes_two_raised_hands():
    class Alphabet:
        depth = True
        labels = ("A", "B")

        def probabilities(self, features):
            return np.tile([.94, .06], (len(features), 1))

    hand = np.random.default_rng(8).normal(size=(21, 3)) * .06
    frames = np.zeros((18, 75, 3))
    frames[:, 0, 1] = -.4
    frames[:, 33:54] = hand
    frames[:, 54:] = hand + [0.3, 1., 0.]
    assert letter_evidence(Alphabet(), frames.reshape(-1, 225))[0] == "A"
    frames[:, 54:, 1] -= .9
    assert letter_evidence(Alphabet(), frames.reshape(-1, 225)) is None


def test_confident_static_handshape_routes_to_letter_but_a_motion_veto_preserves_word():
    word = Prediction("SORRY", "SORRY", .75)
    hand = ("A", .90, .21, .90, .05, .05, .30)
    assert route(word, None, hand, SETTINGS).sign == "A"
    assert route(word, ("SORRY", .89, .63), hand, SETTINGS).sign == "SORRY"
    assert route(word, None, (*hand[:4], .31, *hand[5:]), SETTINGS).sign == "SORRY"


def test_motion_override_uses_stronger_evidence_to_replace_an_unrelated_word():
    word = Prediction("HELLO", "HELLO", .85)
    assert route(word, ("ME", .80, .55), None, SETTINGS) is word
    assert route(word, ("ME", .93, .81), None, SETTINGS).sign == "ME"
    assert route(word, (REJECT, .94, .84), None, SETTINGS) is word


def test_linear_checkpoint_validates_dimensions_and_normalizes_predictions():
    params = {"labels": ["A", "B"], "center": [0.], "scale": [1.],
              "weights": [[-.5], [.5]], "bias": [0., 0.], "depth": False}
    scores = LinearScores(params).probabilities(np.array([[-2.], [2.]]))
    assert np.allclose(scores.sum(axis=1), 1.)
    assert list(scores.argmax(axis=1)) == [0, 1]
    with pytest.raises(ValueError, match="classifier dimensions"):
        LinearScores({**params, "scale": [0.]})
