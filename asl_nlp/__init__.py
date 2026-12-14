"""NLP and text refinement for the ASL dashboard (Colton Moore).

``python app.py --refiner asl_nlp:refine`` connects the dashboard to this package.

* ``rule_refine`` is the deterministic rule-based baseline.
* ``t5_refine`` is the raw output of the T5 language model.
* ``refine`` is what the dashboard shows. It keeps the rule-based sentence when the grammar
  covers the signs, and otherwise the T5 sentence if that preserves the meaning of the signs.
* ``t5_first`` shows the T5 sentence whenever it passes the meaning check.
"""

import os
import threading
import warnings
from dataclasses import dataclass

from .guard import Verdict, check
from .lexicon import kind, normalize
from .rules import Conversion, convert, rule_refine

__all__ = ["Comparison", "Conversion", "check", "compare", "convert", "refine", "rule_refine", "t5_first",
           "t5_refine", "warm_up"]

_lock = threading.Lock()
_model = None
_unavailable = None


@dataclass(frozen=True)
class Comparison:
    signs: tuple  # the recognized glosses, unchanged
    rule_based: str
    t5: str | None  # None when the model is not installed or disabled
    final: str
    source: str  # "t5" or "rules"
    verdict: Verdict | None  # meaning check of the T5 sentence
    notes: tuple


def _load():
    """Load the T5 model once. Returns None when it cannot be used."""
    global _model, _unavailable
    if _model is None and _unavailable is None:
        with _lock:
            if _model is None and _unavailable is None:
                if os.environ.get("ASL_NLP_T5", "on").lower() in {"off", "0", "false"}:
                    _unavailable = "disabled by ASL_NLP_T5"
                else:
                    try:
                        from .t5 import T5Refiner
                        _model = T5Refiner()
                    except Exception as error:  # missing packages, no weights, no network
                        _unavailable = f"{type(error).__name__}: {error}"
                        warnings.warn(f"T5 refiner unavailable, using rules only ({_unavailable})")
    return _model


def warm_up():
    """Load the model ahead of the first sentence. Returns True when T5 is ready."""
    return _load() is not None


def t5_refine(glosses):
    """Raw T5 output for the glosses, or None when the model is unavailable."""
    model = _load()
    return model(list(glosses)) if model else None


def _covered(signs, rule):
    """True when the grammar placed every sign and only met unlisted words where a name belongs.

    The rule-based converter capitalizes a finger-spelled word only as a subject, after NAME,
    or as a place after LIVE, FROM or IN. Anywhere else it has to guess the word's role.
    """
    spelled = [token for token in normalize(signs) if kind(token) == "unknown"]
    return rule.complete and all(token.capitalize() in rule.text.replace(".", " ").replace(",", " ").split()
                                 for token in spelled)


def compare(glosses, model=None, policy="auto"):
    """Run both converters and pick the sentence to display.

    ``policy="auto"`` trusts the rule-based sentence when the grammar placed every sign
    and knows every word, and asks T5 for sequences outside that coverage.
    ``policy="t5"`` prefers the T5 sentence whenever it passes the meaning check.
    The rule-based sentence is always the fallback.
    """
    signs = tuple(glosses)
    rule = convert(signs)
    covered = _covered(signs, rule)
    model = model or _load()
    options = []
    if model and rule.text:
        options = model.candidates(list(signs)) if hasattr(model, "candidates") else [model(list(signs))]
        options = [option for option in options if option]
    generated = options[0] if options else None
    verdict = check(signs, generated) if generated else None
    notes = list(rule.notes)
    if generated and not verdict.preserved:
        # The best beam changed the meaning. Use the first alternative that keeps it.
        for alternative in options[1:]:
            checked = check(signs, alternative)
            if checked.preserved:
                notes.append(f"T5 first choice rejected: {generated}")
                generated, verdict = alternative, checked
                break
    if generated and not verdict.preserved:
        problems = [*(f"dropped {sign}" for sign in verdict.missing), *(f"added '{word}'" for word in verdict.added),
                    *([] if verdict.negation_kept else ["changed negation"])]
        notes.append("T5 sentence rejected: " + ", ".join(problems))
    if generated and verdict.preserved and (policy == "t5" or not covered):
        return Comparison(signs, rule.text, generated, generated, "t5", verdict, tuple(notes))
    return Comparison(signs, rule.text, generated, rule.text, "rules", verdict, tuple(notes))


def refine(glosses):
    """Dashboard entry point: ordered glosses in, English sentence (or None) out."""
    signs = list(glosses)
    rule = convert(signs)
    if _covered(signs, rule):
        return rule.text or None  # covered by the grammar, so the model is not needed
    return compare(signs).final or None


def t5_first(glosses):
    """Alternative entry point that shows the T5 sentence whenever it passes the meaning check."""
    return compare(glosses, policy="t5").final or None
