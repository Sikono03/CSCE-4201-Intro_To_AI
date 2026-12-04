from collections import Counter
from string import ascii_uppercase

import numpy as np
import pytest

from dataset import load_labels
from epee_benchmark import convert, select_examples
from landmarks import FEATURES, extract_video
from predict import Prediction
from sentence_eval import edits, paused_stream, segment_predictions, summarize
from sentence_rules import english_glosses, guarded, refine
from sequence_mode import Phase, SegmentRecognizer, Transcript, mode_labels
from vocabulary_data import LABELS, vocabulary_plan
from vocabulary_replay import choose_clips
from webcam import parse_args
from webcam_modes import ModeSession


class Classifier:
    labels = ("I", "ME", "WANT1", "WATER", "L", "J", "Z", "UNKNOWN")

    def predict(self, sequence, threshold):
        landmark = sequence[np.flatnonzero(sequence[:, 99])[-1], 99]
        token = self.labels[int(landmark) - 1]
        confidence = 0.4 if token == "UNKNOWN" else 0.9
        return Prediction(token if confidence >= threshold else None, token, confidence)


def frames(token, count=20):
    value = np.zeros(FEATURES, dtype=np.float32)
    value[99] = Classifier.labels.index(token) + 1
    return np.stack([value] * count)


def neutral(live, frames=6):
    return [live.update(np.zeros(FEATURES), False) for _ in range(frames)]


def test_order_repetition_and_transition_rejection():
    classifier = Classifier()
    stream = paused_stream([frames("ME"), frames("WANT1"), frames("UNKNOWN"),
                            frames("L", 4), frames("WATER"), frames("WATER")])
    actual = segment_predictions(classifier, classifier.labels, stream, {})
    assert actual == ["ME", "WANT1", "WATER", "WATER"]


def test_accept_once_after_a_neutral_pause():
    live = SegmentRecognizer(Classifier(), ["L"])
    assert live.phase == Phase.IDLE
    for frame in frames("L"):
        assert live.update(frame, True) is None
    assert live.phase == Phase.CANDIDATE
    assert neutral(live, 5) == [None] * 5
    assert neutral(live, 1) == ["L"]
    assert neutral(live) == [None] * 6


def test_manual_can_confirm_completed_segment_and_requires_release():
    live = SegmentRecognizer(Classifier(), ["J"], manual=True)
    for frame in frames("J"):
        live.update(frame, True)
    assert neutral(live) == [None] * 6
    assert live.confirm() == "J"
    assert live.confirm() is None
    for frame in frames("J"):
        live.update(frame, True)
    assert live.confirm() == "J"
    assert live.phase == Phase.WAITING
    for frame in frames("J"):
        assert live.update(frame, True) is None
    assert neutral(live) == [None] * 6
    assert live.phase == Phase.IDLE


def test_unstable_candidates_and_long_segments_abstain():
    live = SegmentRecognizer(Classifier(), ["J", "Z"], max_frames=23)
    for frame in frames("J", 14):
        live.update(frame, True)
    for frame in frames("Z", 6):
        live.update(frame, True)
    assert not any(neutral(live))
    assert live.phase == Phase.UNCERTAIN
    for frame in frames("J", 80):
        assert live.update(frame, True) is None
    assert live.phase == Phase.WAITING
    assert len(live.frames) == 0


def test_letters_and_lexical_pronouns_are_distinct():
    assert mode_labels(Classifier.labels, "alphabet") == ["I", "L", "J", "Z"]
    assert mode_labels(Classifier.labels, "sentence") == ["ME", "WANT1", "WATER", "UNKNOWN"]
    alphabet = Transcript("alphabet")
    for token in "HELLO":
        alphabet.add(token)
    alphabet.space()
    alphabet.add("J")
    alphabet.add("Z")
    assert alphabet.finalize() == "HELLO JZ"
    alphabet.remove()
    assert alphabet.output is None
    assert alphabet.finalize() == "HELLO J"


@pytest.mark.parametrize(("tokens", "english"), [
    (["ME", "WANT1", "WATER"], "I want water."),
    (["YOU", "WANT1", "WATER"], "You want water."),
    (["ME", "NEED", "HELP"], "I need help."),
    (["ME", "NOT", "UNDERSTAND"], "I do not understand."),
    (["ME", "NOTUNDERSTAND"], "I do not understand."),
    (["YOU", "NOT", "THIRSTY"], "You are not thirsty."),
    (["PLEASE", "HELP", "ME"], "Please help me."),
    (["ME", "WANT1", "UNKNOWN"], None),
    (["ME", "NOT"], None),
])
def test_rule_refinement_composes_and_abstains(tokens, english):
    assert refine(tokens) == english


def test_external_refiner_adapter_and_negation():
    captured = []

    def external(tokens):
        captured.append(tokens)
        tokens.append("MUTATED")
        return "I understand."

    transcript = Transcript("sentence")
    for token in ["ME", "NOT", "UNDERSTAND"]:
        transcript.add(token)
    assert transcript.finalize(guarded(english_glosses(external))) is None
    assert captured == [["I", "NOT", "UNDERSTAND", "MUTATED"]]
    assert transcript.raw == "ME NOT UNDERSTAND"
    assert transcript.finalize(guarded(lambda _: "I don't understand.")) == "I don't understand."
    transcript.clear()
    assert transcript.finalize(refine) is None and transcript.raw == ""


def test_modes_cli_and_session_switches_keep_drafts():
    assert parse_args(["--preset", "alphabet"])[1].mode == "alphabet"
    assert parse_args(["--preset", "expanded"])[1].mode == "sentence"
    assert parse_args(["--mode", "sentence"])[1].preset == "vocabulary"
    assert parse_args(["--preset", "improved"])[1].mode is None
    live = ModeSession("sentence", lambda _: (Classifier(), "test model", {}), refine, {})
    for token in ("ME", "WANT1", "WATER"):
        for frame in paused_stream([frames(token)]):
            live.frame(frame, bool(np.any(frame[99:])))
    live.key(13)
    assert live.transcript.output == "I want water."
    live.key(ord("a"))
    assert live.transcript.raw == ""
    live.record("L")
    live.key(ord(" "))
    live.record("J")
    assert live.transcript.raw == "L J"
    live.key(ord("s"))
    assert live.transcript.output == "I want water."
    live.key(127)
    assert live.transcript.raw == "ME WANT1"


def test_sequence_metrics_and_report_contract():
    assert edits(["ME", "WANT", "WATER"], ["ME", "NEED", "WATER", "YOU"]) == {
        "insertions": 1, "substitutions": 1, "deletions": 0,
    }
    assert summarize([{"reference": ["ME"], "actual": [], "edits": edits(["ME"], [])}])["word_error_rate"] == 1


def test_epee_preserves_hand_order_and_pronoun_role():
    points = np.zeros((1, 128, 3), dtype=np.float32)
    points[0, 42:44, :2] = [[0.3, 0.5], [0.7, 0.5]]
    points[0, 0, :2] = [0.25, 0.75]
    points[0, 21, :2] = [0.75, 0.75]
    frame = convert(points)[0]
    assert frame[99] < 0 < frame[162]
    row = {"gloss_sequence": "I | NEED", "hand_slots": "verified", "clip_id": "clerc_v04_0001"}
    assert list(select_examples([row], {"ME", "NEED"})) == [(row, ["ME", "NEED"])]


def test_vocabulary_manifest_uses_exact_glosses_and_multiple_signers():
    labels = load_labels(LABELS)
    assert "ME" in labels and "I" not in labels
    assert "WANT1" in labels and "WANT2" not in labels
    assert not set(labels) & set(ascii_uppercase)
    catalog = {
        split: [{"Participant ID": f"{split}_{i}", "Video file": f"{split}_{label}_{i}.mp4", "Gloss": label}
                for label in labels for i in range(2)]
        for split in ("train", "val", "test")
    }
    planned = vocabulary_plan(catalog, labels)
    assert Counter(row["label"] for row in planned["train"]) == dict.fromkeys(labels, 2)
    catalog["test"] = [row for row in catalog["test"] if not row["Participant ID"].endswith("_1")]
    with pytest.raises(ValueError, match="at least two signers"):
        vocabulary_plan(catalog, labels)


def test_tracking_cap_samples_real_clip_endpoints(monkeypatch):
    class Capture:
        counter = 0

        def get(self, _):
            return 40

        def read(self):
            if self.counter == 40:
                return False, None
            frame = self.counter
            self.counter += 1
            return True, frame

        def release(self):
            pass

    tracked = []

    def process(frame, tracker):
        tracked.append(frame)
        return None, np.full(FEATURES, frame, dtype=np.float32)

    monkeypatch.setattr("landmarks.cv2.VideoCapture", lambda _: Capture())
    monkeypatch.setattr("landmarks.process_frame", process)
    sequence = extract_video("fixture.mp4", None, tracking_frames=24)
    assert len(set(tracked)) == 24 and tracked[0] == 0 and tracked[-1] == 39
    assert sequence.shape == (30, FEATURES)


def test_rehearsal_uses_one_validation_signer_and_distinct_takes():
    rows = [{"signer": "s1", "label": "ME", "path": "a.mp4"},
            {"signer": "s1", "label": "ME", "path": "b.mp4"},
            {"signer": "s2", "label": "NEED", "path": "c.mp4"}]
    manifest = {"splits": {"val": rows}}
    assert choose_clips(manifest, ["ME", "ME"]) == ["a.mp4", "b.mp4"]
    with pytest.raises(ValueError, match="No validation signer"):
        choose_clips(manifest, ["ME", "NEED"])
