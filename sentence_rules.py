"""Small, local grammar for supported gloss sequences."""

import re


SUBJECTS = {"ME": "I", "I": "I", "YOU": "you", "WE": "we", "THEY": "they"}
OBJECTS = {**SUBJECTS, "ME": "me", "I": "me", "WATER": "water", "FOOD": "food",
           "HELP": "help", "HOME": "home", "SCHOOL": "school"}
VERBS = {"WANT1": "want", "WANT": "want", "NEED": "need", "LOVE": "love", "LIKE": "like",
         "HELP": "help", "GO": "go", "UNDERSTAND": "understand", "KNOW": "know"}
ADJECTIVES = {"HUNGRY", "THIRSTY", "HAPPY", "SAD", "GOOD", "BAD"}
INTERJECTIONS = {"HELLO": "Hello.", "YES": "Yes.", "NO": "No.", "SORRY": "Sorry.",
                 "THANKYOU": "Thank you."}
NEGATION = {"NOT", "NO", "NOTUNDERSTAND"}
NEGATIVE_WORDS = re.compile(r"\b(?:no|not|never|nothing|nobody|none|neither|\w+n['’]t)\b", re.I)


def refine(glosses):
    """Render a limited grammar and abstain when a parse would require guessing."""
    if len(glosses) == 1:
        return INTERJECTIONS.get(glosses[0])
    if not glosses:
        return None
    start, *clause = glosses
    subject = SUBJECTS.get(start)
    imperative = start == "PLEASE"
    if not (subject or imperative) or not clause:
        return None
    negative = clause[0] in {"NOT", "NOTUNDERSTAND"}
    if clause[0] == "NOT":
        clause = clause[1:]
    if not clause:
        return None
    predicate, *objects = clause
    if predicate == "NOTUNDERSTAND":
        predicate = "UNDERSTAND"
    lead = "Please" if imperative else subject
    if predicate in ADJECTIVES and not objects and not imperative:
        copula = "am" if subject == "I" else "are"
        phrase = [lead, copula, *(["not"] if negative else []), predicate.lower()]
    elif predicate in VERBS and len(objects) <= 1 and all(token in OBJECTS for token in objects):
        if imperative and predicate != "HELP":
            return None
        verb = VERBS[predicate]
        tail = list(map(OBJECTS.get, objects))
        if verb == "go" and tail == ["school"]:
            tail = ["to", "school"]
        phrase = [lead, *(["do", "not"] if negative else []), verb, *tail]
    else:
        return None
    text = " ".join(phrase)
    return text[0].upper() + text[1:] + "."


def guarded(refiner):
    """Keep the raw display when an external refiner drops explicit negation."""
    def checked(glosses):
        negative = bool(NEGATION.intersection(glosses))
        text = refiner(glosses)
        if negative and isinstance(text, str) and not NEGATIVE_WORDS.search(text):
            return None
        return text
    return checked


def english_glosses(refiner):
    """Adapt source-specific lexical codes for the external English refiner."""
    def adapt(glosses):
        words = ["WANT" if token == "WANT1" else token for token in glosses]
        if words and words[0] == "ME":
            words[0] = "I"
        return refiner(words)
    return adapt
