"""Meaning-preservation check between recognized glosses and an English rendering.

A language model can produce fluent text that says something the signer did not sign.
The check compares content words in both directions and compares polarity, so a
refined sentence is only accepted when it adds no content, drops no sign and keeps
any negation.
"""

import re
from dataclasses import dataclass

from .lexicon import (ADJECTIVES, INTERJECTIONS, MODALS, NEGATORS, NOUNS, POSSESSIVES, PRONOUNS,
                      QUESTION_WORDS, TIMES, VERBS, kind, normalize, verb_forms)

FUNCTION_WORDS = set("""a an the to am is are was were be been being do does did will would not and at in
    on for of about with from already have has had there some any so very too just also it this
    that these those s""".split())
PARTICIPLES = {"eat": "eaten", "go": "gone", "see": "seen", "know": "known", "give": "given",
               "forget": "forgotten", "drive": "driven", "write": "written", "take": "taken", "do": "done",
               "get": "gotten", "drink": "drunk", "swim": "swum", "sing": "sung", "ride": "ridden"}
CONTRACTIONS = (("can't", "cannot"), ("won't", "will not"), ("n't", " not"), ("i'm", "i am"), ("'re", " are"),
                ("'ll", " will"), ("'ve", " have"), ("what's", "what is"), ("where's", "where is"),
                ("who's", "who is"), ("how's", "how is"), ("it's", "it is"), ("he's", "he is"),
                ("she's", "she is"), ("that's", "that is"), ("'s", ""), ("’", "'"))
NEGATIVE = re.compile(r"\b(?:no|not|never|cannot|nothing|nobody|none|neither)\b")
OPTIONAL = {"FINISH", "WILL", "?", "PLEASE"}  # aspect, tense and politeness markers need no word of their own


@dataclass(frozen=True)
class Verdict:
    preserved: bool
    missing: tuple  # signs with no word in the English text
    added: tuple  # content words in the English text that no sign supports
    negation_kept: bool


def words(text):
    text = text.lower().replace("’", "'")
    for short, long in CONTRACTIONS:
        text = text.replace(short, long)
    return re.findall(r"[a-z0-9]+", text)


def inflections(word):
    """Surface forms a finger-spelled or unlisted word may take in English."""
    third, past, progressive = verb_forms(word)
    forms = {word, third, past, progressive, word + "s", word + "es", word + "d", word + "ing", word + "ly"}
    if len(word) > 2 and word[-1] not in "aeiouwy" and word[-2] in "aeiou":
        forms |= {word + word[-1] + "ed", word + word[-1] + "ing"}
    return forms | ({PARTICIPLES[word]} if word in PARTICIPLES else set())


def surface_forms(gloss):
    """English words that count as a rendering of one normalized gloss."""
    if gloss in PRONOUNS:
        subject, object_, possessive, _ = PRONOUNS[gloss]
        return {subject.lower(), object_, possessive, possessive + "s", "mine" if subject == "I" else subject.lower()}
    if gloss in POSSESSIVES:
        owner = next(forms for forms in PRONOUNS.values() if forms[2] == POSSESSIVES[gloss])
        return {owner[0].lower(), owner[1], owner[2], owner[2] + "s"}
    if gloss in MODALS:
        return {MODALS[gloss], {"can": "could", "will": "would", "must": "must", "should": "should"}[MODALS[gloss]],
                "cannot" if gloss == "CAN" else MODALS[gloss]}
    if gloss in TIMES:
        return {TIMES[gloss][0]}
    if gloss in QUESTION_WORDS:
        return {QUESTION_WORDS[gloss]}
    if gloss == "THANKYOU":
        return {"thank", "thanks"}
    forms = set()
    if gloss in INTERJECTIONS:
        forms.add(INTERJECTIONS[gloss])
    if gloss in ADJECTIVES:
        forms.add(ADJECTIVES[gloss])
    if gloss in VERBS:
        forms |= inflections(VERBS[gloss])
    if gloss in NOUNS:
        noun = NOUNS[gloss][0].lower()
        forms |= {noun, noun + "s", noun + "es", noun[:-1] + "ies" if noun.endswith("y") else noun}
    return forms or inflections(gloss.lower())


def negated(glosses):
    tokens = normalize(glosses)
    return any(token in NEGATORS or token == "CANNOT" for token in tokens)


def check(glosses, text):
    """Compare recognized glosses with an English rendering."""
    tokens = [t for t in normalize(glosses) if t != "?"]
    spoken = set(words(text))
    forms = {token: surface_forms(token) for token in tokens if token not in NEGATORS and token != "CANNOT"}
    missing = tuple(token for token, accepted in forms.items() if token not in OPTIONAL and not accepted & spoken)
    supported = set().union(*forms.values()) if forms else set()
    allowed = FUNCTION_WORDS | supported
    opening = next((kind(token) for token in tokens if token not in INTERJECTIONS), None)
    if opening in {"verb", "adjective", "negator", "modal"}:
        allowed = allowed | {"i"}  # a dropped subject is read as first person
    if "THANKYOU" in tokens:
        allowed = allowed | {"you"}
    added = tuple(sorted(word for word in spoken - allowed if not NEGATIVE.fullmatch(word)))
    polarity = bool(NEGATIVE.search(" ".join(words(text)))) == negated(glosses)
    return Verdict(not missing and not added and polarity, missing, added, polarity)
