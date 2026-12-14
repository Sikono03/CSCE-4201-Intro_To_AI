"""Tests for Colton's NLP component. None of them needs the T5 weights."""

import random

import pytest

import asl_nlp
from asl_nlp import compare, refine, rule_refine, t5_first
from asl_nlp.data import HELD_OUT, load_eval, synthetic_pairs
from asl_nlp.evaluate import chrf, normal
from asl_nlp.guard import check
from asl_nlp.lexicon import normalize
from asl_nlp.rules import convert
from nlp_interface import load_refiner, render_signs
from sentence_rules import english_glosses, guarded

DASHBOARD_SIGNS = """HELLO NO SORRY THANKYOU YES GO HELP HOME HUNGRY LIKE LOVE ME NEED NOT NOTUNDERSTAND PLEASE
    SCHOOL THIRSTY UNDERSTAND WANT1 WATER YOU""".split()


@pytest.fixture(autouse=True)
def rules_only(monkeypatch):
    """Keep the suite fast and offline: the hybrid falls back to the rule-based converter."""
    monkeypatch.setenv("ASL_NLP_T5", "off")
    monkeypatch.setattr(asl_nlp, "_model", None)
    monkeypatch.setattr(asl_nlp, "_unavailable", None)


@pytest.mark.parametrize("glosses, english", [
    ("ME WANT1 WATER", "I want water."),
    ("ME HUNGRY", "I am hungry."),
    ("ME NOT THIRSTY", "I am not thirsty."),
    ("ME NOTUNDERSTAND", "I do not understand."),
    ("ME UNDERSTAND NOT", "I do not understand."),
    ("ME GO SCHOOL", "I go to school."),
    ("ME GO HOME", "I go home."),
    ("ME WANT1 GO HOME", "I want to go home."),
    ("ME WANT1 YOU HELP ME", "I want you to help me."),
    ("ME NEED HELP", "I need help."),
    ("PLEASE HELP ME", "Please help me."),
    ("PLEASE YOU HELP ME", "Please help me."),
    ("ME NEED WATER PLEASE", "I need water, please."),
    ("YOU HUNGRY YOU", "Are you hungry?"),
    ("YOU WANT1 WATER YOU", "Do you want water?"),
    ("WATER ME WANT1", "I want water."),
    ("HELLO HOW YOU", "Hello, how are you?"),
    ("YES ME UNDERSTAND", "Yes, I understand."),
    ("NO ME NOT WANT1 HELP", "No, I do not want help."),
    ("THANKYOU YOUR HELP", "Thank you for your help."),
    ("THANKYOU", "Thank you."),
    ("WHERE MY HOME", "Where is my home?"),
    ("YOUR NAME WHAT", "What is your name?"),
    ("WHAT YOU WANT", "What do you want?"),
    ("WHY YOU SAD", "Why are you sad?"),
    ("ME NAME COLTON", "My name is Colton."),
    ("ME NAME C O L T O N", "My name is Colton."),
    ("BAHAR NEED HELP", "Bahar needs help."),
    ("SHE NOT LIKE COFFEE", "She does not like coffee."),
    ("YESTERDAY SHE GO WORK", "Yesterday she went to work."),
    ("ME LATER CALL YOU", "I will call you later."),
    ("ME CANNOT GO", "I cannot go."),
    ("ME HUNGRY ME WANT1 FOOD", "I am hungry. I want food."),
    ("ME LIKE PIZZA COFFEE", "I like pizza and coffee."),
    ("GOOD MORNING", "Good morning."),
])
def test_rule_based_converter(glosses, english):
    assert rule_refine(glosses.split()) == english


def test_rule_based_converter_handles_recognizer_artifacts():
    assert rule_refine(["ME", "ME", "WANT1", "WATER", "WATER"]) == "I want water."
    assert rule_refine(["ME", "|", "WANT1", "|", "WATER"]) == "I want water."
    assert rule_refine(["me", "want1", "water"]) == "I want water."
    assert rule_refine([]) is None and rule_refine(["|"]) is None
    assert normalize(["WANT1", "NOTUNDERSTAND", "thank-you", "C", "O", "L"]) == ["WANT", "NOT", "UNDERSTAND", "THANKYOU", "COL"]


def test_dropped_subject_is_read_as_first_person_and_reported():
    result = convert(["WANT1", "WATER"])
    assert result.text == "I want water."
    assert "assumed a first-person subject" in result.notes
    assert convert(["GO", "HOME"]).text == "Go home."  # an action verb alone stays a command


def test_unparsed_signs_stay_visible():
    result = convert(["ME", "YOU"])
    assert not result.complete and "you" in result.text.lower()
    assert convert(["HUNGRY", "HELP"]).text == "I am hungry help."


def test_rule_based_converter_never_drops_a_sign_or_negation():
    generator = random.Random(4201)
    for _ in range(3000):
        glosses = [generator.choice(DASHBOARD_SIGNS + ["COLTON"]) for _ in range(generator.randint(1, 6))]
        text = rule_refine(glosses)
        verdict = check(glosses, text)
        polite_command = "PLEASE" in glosses and verdict.missing == ("YOU",)  # "please (you) help" is a command
        assert text and text[0].isupper() and text[-1] in ".?"
        assert verdict.negation_kept and (not verdict.missing or polite_command), (glosses, text, verdict)


@pytest.mark.parametrize("glosses, text, preserved", [
    ("ME WANT1 WATER", "I want water.", True),
    ("ME GO SCHOOL", "I'm going to school.", True),
    ("ME NOTUNDERSTAND", "I don't understand.", True),
    ("ME NOT UNDERSTAND", "I understand.", False),
    ("ME UNDERSTAND", "I do not understand.", False),
    ("ME WANT1 WATER", "I want water and food.", False),
    ("ME LOVE YOU", "I love.", False),
    ("YOU HUNGRY", "I am hungry.", False),
    ("WANT1 WATER", "I want water.", True),
])
def test_meaning_check(glosses, text, preserved):
    assert check(glosses.split(), text).preserved is preserved


def test_meaning_check_names_the_problem():
    verdict = check(["ME", "NOT", "LIKE", "SCHOOL"], "I like the big school.")
    assert verdict.added == ("big",) and not verdict.negation_kept and not verdict.missing


def test_t5_sentence_is_shown_only_when_meaning_is_preserved():
    faithful = compare(["ME", "GO", "SCHOOL"], model=lambda glosses: "I am going to school.", policy="t5")
    assert (faithful.final, faithful.source) == ("I am going to school.", "t5")
    assert faithful.rule_based == "I go to school." and faithful.signs == ("ME", "GO", "SCHOOL")
    unfaithful = compare(["ME", "NOT", "HUNGRY"], model=lambda glosses: "I am hungry.", policy="t5")
    assert (unfaithful.final, unfaithful.source) == ("I am not hungry.", "rules")
    assert unfaithful.t5 == "I am hungry." and "changed negation" in unfaithful.notes[-1]
    invented = compare(["ME", "WANT1", "WATER"], model=lambda glosses: "I want cold water now.", policy="t5")
    assert invented.source == "rules" and "added 'cold'" in invented.notes[-1]
    assert compare(["HELLO"], model=lambda glosses: "Hello, I am.", policy="t5").final == "Hello."


def test_combined_output_uses_t5_outside_the_grammar():
    covered = compare(["ME", "GO", "SCHOOL"], model=lambda glosses: "I am going to school.")
    assert (covered.final, covered.source) == ("I go to school.", "rules")
    unseen = compare(["SHE", "DANCE"], model=lambda glosses: "She dances.")
    assert (unseen.final, unseen.source, unseen.rule_based) == ("She dances.", "t5", "She is a dance.")
    named = compare(["SIKONO", "LOVE", "SCHOOL"], model=lambda glosses: "Sikono loves to school.")
    assert (named.final, named.source) == ("Sikono loves school.", "rules")  # a name is within the grammar
    hallucinated = compare(["ME", "WANT", "TACO"], model=lambda glosses: "I want a pizza.")
    assert (hallucinated.final, hallucinated.source) == ("I want taco.", "rules")


def test_first_beam_that_keeps_the_meaning_is_used():
    class Beams:
        def candidates(self, glosses):
            return ["I live in Dallas.", "I live in Denton.", "I live Denton."]

    result = compare(["ME", "LIVE", "DENTON"], model=Beams(), policy="t5")
    assert (result.final, result.source) == ("I live in Denton.", "t5")
    assert "T5 first choice rejected: I live in Dallas." in result.notes


def test_unlisted_words_between_subject_and_object_are_read_as_verbs():
    assert rule_refine(["ZED", "JUGGLE", "BALLS"]) == "Zed juggles balls."
    assert rule_refine(["ME", "NOT", "JUGGLE", "BALLS"]) == "I do not juggle balls."
    assert rule_refine(["ME", "FROM", "OHIO"]) == "I am from Ohio."
    assert rule_refine(["ME", "LIVE", "AUSTIN"]) == "I live in Austin."
    assert rule_refine(["MY", "UNCLE", "FIREFIGHTER"]) == "My uncle is a firefighter."
    assert rule_refine(["ME", "GO", "STORE", "WITH", "MOTHER"]) == "I go to the store with mother."


def test_refine_falls_back_to_rules_without_the_model():
    assert not asl_nlp.warm_up()
    assert refine(["ME", "WANT1", "WATER"]) == "I want water."
    assert asl_nlp.t5_refine(["ME", "WANT1", "WATER"]) is None
    assert refine([]) is None and t5_first(["ME", "HUNGRY"]) == "I am hungry."


def test_dashboard_handoff():
    refiner = load_refiner("asl_nlp:refine")
    output = render_signs(["ME", "WANT1", "WATER"], refiner)
    assert output.signs == ("ME", "WANT1", "WATER") and output.raw_text == "ME WANT1 WATER"
    assert output.refined_english == "I want water."
    adapted = guarded(english_glosses(refiner))  # the wrapper app.py and webcam.py apply
    assert adapted(["ME", "NOTUNDERSTAND"]) == "I do not understand."
    assert adapted(["NO", "ME", "NOT", "WANT1", "HELP"]) == "No, I do not want help."
    assert render_signs([], refiner).refined_english is None


def test_training_pairs_are_reproducible_and_keep_evaluation_unseen():
    pairs = synthetic_pairs(400, seed=7)
    assert pairs == synthetic_pairs(400, seed=7) and len({gloss for gloss, _ in pairs}) == 400
    assert not any(HELD_OUT.intersection(gloss.split()) for gloss, _ in pairs)
    faithful = sum(check(gloss.split(), text).preserved for gloss, text in pairs)
    assert faithful >= 0.99 * len(pairs)
    assert all(text[0].isupper() and text[-1] in ".?" for _, text in pairs)


def test_evaluation_set_and_metrics():
    items = load_eval()
    assert {item["split"] for item in items} == {"dev", "test", "test2", "test3"}
    assert {item["category"] for item in items} == {"core", "extended", "oov", "noisy"}
    assert all(item["glosses"] and item["references"] for item in items)
    assert len(load_eval("test")) >= 70
    assert normal("I don't understand!") == normal("i do not understand.")
    assert normal("Are you hungry?") != normal("You are hungry.")
    assert chrf("I want water.", "I want water.") == 1.0
    assert chrf("I want water.", "I want a glass of water.") > chrf("I want water.", "Where is the bathroom?")


def test_dashboard_draft_end_to_end():
    try:
        from unified_recognition import SignDraft
    except Exception as error:  # the recognizer's packages are not installed in this environment
        pytest.skip(f"recognizer unavailable: {error}")
    draft = SignDraft()
    for token in ["ME", "NAME", "|", "C", "O", "L", "T", "O", "N", "|"]:
        draft.append(token)
    refiner = guarded(english_glosses(load_refiner("asl_nlp:refine")))
    assert draft.raw == "ME NAME / C O L T O N"
    assert draft.finalize(refiner) == "My name is Colton."


def test_fine_tuned_checkpoint_when_present():
    """Runs only on a machine that has trained the model (python -m asl_nlp.train)."""
    pytest.importorskip("transformers")
    from asl_nlp.t5 import CHECKPOINT, T5Refiner

    if not (CHECKPOINT / "config.json").exists():
        pytest.skip("no fine-tuned checkpoint")
    model = T5Refiner(CHECKPOINT)
    assert compare(["ME", "WANT1", "WATER"], model, "t5").final == "I want water."
    assert compare(["YOU", "HUNGRY", "YOU"], model, "t5").final == "Are you hungry?"
    unseen = compare(["ME", "NOT", "LIKE", "ZUCCHINI"], model)
    assert check(["ME", "NOT", "LIKE", "ZUCCHINI"], unseen.final).preserved
