"""Rule-based ASL gloss to English converter. This is the baseline the T5 refiner is compared with.

The converter is deterministic and never drops a recognized sign. It reorders
topic-comment sequences, restores the words ASL leaves out (copulas, do-support,
articles, infinitive "to", prepositions after motion verbs) and agrees verbs with
their subjects. Anything it cannot parse is kept in the output in sign order.
"""

from dataclasses import dataclass

from .lexicon import (ADJECTIVES, INTERJECTIONS, MODALS, MOTION, NEGATORS, NOUNS, OWNED, PLACES,
                      POSSESSIVES, PREPOSITIONS, PRONOUNS, QUESTION_WORDS, STATIVE, TAKES_INFINITIVE, TIMES,
                      VERBS, be, do, kind, normalize, verb_forms)

FIXED = {
    ("GOOD", "MORNING"): "Good morning.", ("GOOD", "NIGHT"): "Good night.",
    ("GOOD", "AFTERNOON"): "Good afternoon.", ("HOW", "YOU"): "How are you?",
    ("NICE", "MEET", "YOU"): "Nice to meet you.", ("SEE", "YOU", "LATER"): "See you later.",
    ("SEE", "YOU", "TOMORROW"): "See you tomorrow.",
}
JOINING = {"HELLO", "YES", "NO", "SORRY"}  # interjections that attach to a clause with a comma
VERB_NOUNS = {"HELP", "WORK"}  # read as a noun when nothing follows them


@dataclass(frozen=True)
class Conversion:
    """English text plus the caveats a reader should know about."""

    text: str
    complete: bool  # False when some signs could not be placed by the grammar
    notes: tuple


@dataclass
class Phrase:
    words: list
    person: str = "3s"
    proper: bool = False


def plain(token):
    """English word for a gloss the grammar could not place."""
    for table in (INTERJECTIONS, ADJECTIVES, VERBS, MODALS, QUESTION_WORDS, PREPOSITIONS):
        if token in table:
            return table[token]
    if token in PRONOUNS:
        return PRONOUNS[token][1]
    if token in TIMES:
        return TIMES[token][0]
    return NOUNS[token][0] if token in NOUNS else POSSESSIVES.get(token, token.lower())


def article(word):
    return "an" if word[0].lower() in "aeiou" else "a"


def nounish(token):
    return token in NOUNS or kind(token) == "unknown"


def noun_phrase(tokens, start, subject=False, more=False):
    """Parse one noun phrase at ``start``. Returns (Phrase, next index) or None."""
    if start >= len(tokens):
        return None
    token, following = tokens[start], tokens[start + 1:]
    owner = POSSESSIVES.get(token)
    if owner is None and token in PRONOUNS and subject and following and following[0] in OWNED \
            and (len(following) > 1 or more):
        owner = PRONOUNS[token][2]
    if owner and following and nounish(following[0]):
        end = start + 1
        while end < len(tokens) and kind(tokens[end]) == "unknown" and not (
                subject and not more and end > start + 1 and end == len(tokens) - 1):
            end += 1
        if end < len(tokens) and tokens[end] in NOUNS and (end == start + 1 or not subject or more):
            end += 1
        end = max(end, start + 2)
        words = [NOUNS[t][0] if t in NOUNS else t.lower() for t in tokens[start + 1:end]]
        return Phrase([owner, *words]), end
    if token in PRONOUNS:
        forms = PRONOUNS[token]
        return Phrase([forms[0] if subject else forms[1]], forms[3], forms[0] == "I"), start + 1
    if token in NOUNS and not (subject and token in VERB_NOUNS):
        word, determiner, _ = NOUNS[token]
        if subject and determiner in {"a", "an"}:
            determiner = "the"
        return Phrase([determiner, word] if determiner else [word], proper=word[0].isupper()), start + 1
    if kind(token) == "unknown":
        # Unlisted tokens are finger-spelled words. A subject is most likely a name.
        return Phrase([token.capitalize() if subject else token.lower()], proper=subject), start + 1
    return None


def verb_phrase(tokens):
    """Parse a verb and its complements. Returns (English base verb, complement words, leftovers)."""
    gloss, rest = tokens[0], list(tokens[1:])
    words, leftovers = [], []
    if gloss in TAKES_INFINITIVE and rest:
        nested = None
        if rest[0] in VERBS and not (rest[0] in VERB_NOUNS and len(rest) == 1):
            nested = rest
        elif gloss in {"WANT", "NEED"} and rest[0] in PRONOUNS and len(rest) > 1 and rest[1] in VERBS:
            words.append(PRONOUNS[rest[0]][1])
            nested = rest[1:]
        if nested:
            base, complements, leftovers = verb_phrase(nested)
            return VERBS.get(gloss, gloss.lower()), [*words, "to", base, *complements], leftovers
    index, listed = 0, False
    while index < len(rest):
        token = rest[index]
        if token in NOUNS and gloss in MOTION:
            word, determiner, preposition = NOUNS[token]
            if token not in PLACES:
                preposition = "to"
            words += [w for w in (preposition, determiner if preposition else "", word) if w]
            index += 1
        elif token in ADJECTIVES:
            words.append(ADJECTIVES[token])
            index += 1
        elif gloss == "LIVE" and kind(token) == "unknown":
            words += ["in", token.capitalize()]  # a finger-spelled word after LIVE is a place
            index += 1
        elif token in PREPOSITIONS and index + 1 < len(rest):
            words.append(PREPOSITIONS[token])
            index += 1
            if kind(rest[index]) == "unknown" and token in {"FROM", "IN"}:
                words.append(rest[index].capitalize())
                index += 1
            elif parsed := noun_phrase(rest, index):
                words += parsed[0].words
                index = parsed[1]
        elif token in VERBS and token not in NOUNS:
            base, complements, nested = verb_phrase(rest[index:])
            return VERBS.get(gloss, gloss.lower()), [*words, "to", base, *complements], [*leftovers, *nested]
        else:
            parsed = noun_phrase(rest, index)
            if parsed:
                words += [*(["and"] if listed else []), *parsed[0].words]
                index, listed = parsed[1], True
                continue
            leftovers.append(plain(token))
            index += 1
        listed = False
    return VERBS.get(gloss, gloss.lower()), words, leftovers


def unlisted_verb(subject, rest):
    """Guess that an unlisted word is a verb when it sits between a subject and an object."""
    if subject is None or subject.words[-1] == "name" or len(rest) < 2 or kind(rest[0]) != "unknown":
        return False
    return nounish(rest[1]) or rest[1] in PRONOUNS or rest[1] in POSSESSIVES


def finite(base, person, tense, negation, modal, already=False):
    """Words of a finite verb group for a statement."""
    third, past, _ = verb_forms(base)
    if modal:
        return ["cannot", base] if modal == "can" and negation == "not" else \
            [modal, *([negation] if negation else []), base]
    if tense == "future":
        return ["will", *([negation] if negation else []), base]
    if negation == "not":
        return [do(person, tense), "not", base]
    form = past if tense == "past" else third if person == "3s" else base
    return [*([negation] if negation else []), *(["already"] if already and tense == "past" else []), form]


def clause(tokens, notes):
    """Convert one clause. Returns (words, end punctuation, may lower-case first word, complete)."""
    tokens = list(tokens)
    please = None
    if tokens[0] == "PLEASE":
        please, tokens = "front", tokens[1:]
    elif tokens[-1] == "PLEASE":
        please, tokens = "end", tokens[:-1]
    if not tokens:
        return ["please"], ".", True, True
    question = "?" in tokens
    tokens = [t for t in tokens if t != "?"] or ["?"]
    embedded = any(a in PRONOUNS and a != tokens[0] and b in VERBS for a, b in zip(tokens[1:], tokens[2:]))
    if len(tokens) >= 3 and tokens[0] == tokens[-1] and tokens[0] in PRONOUNS and not embedded:
        question, tokens = True, tokens[:-1]  # pronoun copy marks a yes/no question

    tense, adverb, adverb_first = "present", None, False
    for index, token in enumerate(tokens):
        if token in TIMES and len(tokens) > 1:
            adverb, marked = TIMES[token]
            tense, adverb_first = marked or tense, index == 0
            del tokens[index]
            break
    already = False
    if "FINISH" in tokens and any(t in VERBS and t != "FINISH" for t in tokens):
        tokens.remove("FINISH")
        tense, already = "past", True
    if "WILL" in tokens and len(tokens) > 1:
        tokens.remove("WILL")
        tense = "future"

    wh = None
    if tokens[0] in QUESTION_WORDS:
        wh = QUESTION_WORDS[tokens.pop(0)]
    elif len(tokens) > 1 and tokens[-1] in QUESTION_WORDS:
        wh = QUESTION_WORDS[tokens.pop()]

    negation = None
    if "CANNOT" in tokens:
        tokens[tokens.index("CANNOT")] = "CAN"
        negation = "not"
    for index, token in enumerate(tokens):
        if token in NEGATORS and len(tokens) > 1:
            negation = "never" if token == "NEVER" else "not"
            del tokens[index]
            break

    if len(tokens) >= 3 and kind(tokens[0]) in {"noun", "unknown"} and tokens[1] in PRONOUNS \
            and kind(tokens[2]) in {"verb", "modal"}:
        tokens.append(tokens.pop(0))  # topic-comment order: WATER ME WANT
    if len(tokens) == 2 and tokens[0] in ADJECTIVES and tokens[1] in PRONOUNS:
        tokens.reverse()

    subject, rest = None, tokens
    if tokens and kind(tokens[0]) not in {"verb", "adjective", "modal"} or tokens and tokens[0] in VERB_NOUNS \
            and len(tokens) > 1 and kind(tokens[1]) in {"verb", "adjective"}:
        parsed = noun_phrase(tokens, 0, subject=True, more=bool(wh))
        if parsed:
            subject, rest = parsed[0], tokens[parsed[1]:]
    modal = None
    if rest and rest[0] in MODALS:
        modal, rest = MODALS[rest[0]], rest[1:]

    complete, body, leftovers = True, [], []
    predicate = None  # "adjective", "verb" or "noun"
    if rest and rest[0] in ADJECTIVES:
        predicate = "adjective"
        described = []
        while rest and rest[0] in ADJECTIVES:
            described.append(ADJECTIVES[rest.pop(0)])
        body = described if len(described) == 1 else [*described[:-1], "and", described[-1]]
        leftovers = [plain(t) for t in rest]
    elif rest and (rest[0] in VERBS or unlisted_verb(subject, rest)):
        predicate = "verb"
        base, body, leftovers = verb_phrase(rest)
    elif rest:
        predicate = "noun"
        named = subject and subject.words[-1] == "name"
        index = 0
        while index < len(rest):
            token = rest[index]
            if token in PREPOSITIONS and index + 1 < len(rest):
                body.append(PREPOSITIONS[token])
                if kind(rest[index + 1]) == "unknown" and token in {"FROM", "IN"}:
                    body.append(rest[index + 1].capitalize())
                    index += 1
                index += 1
                continue
            parsed = None if token in PRONOUNS else noun_phrase(rest, index)
            if not parsed:
                leftovers.append(plain(token))
                index += 1
                continue
            words = parsed[0].words
            if kind(token) == "unknown":
                words = [token.capitalize()] if named else [article(token), token.lower()]
            elif token in PLACES and subject and len(subject.words) == 1 and token != "HOME":
                words = ["at", *words]
            body += words
            index = parsed[1]

    if subject is None and predicate in {"adjective", "verb"} and not wh:
        first = rest[0] if predicate == "verb" else None
        if predicate == "adjective" or please != "front" and (first in STATIVE or negation or modal or question
                                                              or tense != "present"):
            subject = Phrase(["I"], "1s", True)
            notes.append("assumed a first-person subject")
    person = subject.person if subject else "3s"
    if leftovers:
        complete = False
        notes.append("kept unparsed signs: " + " ".join(leftovers))

    if predicate is None or predicate == "noun" and (subject is None or not body):
        if subject is None:
            words = [*([wh] if wh else []), *map(plain, tokens), *([negation] if negation else [])]
            return [*words[:-1], words[-1] + ",", "please"] if please else words, \
                "?" if question or wh else ".", True, False
        if wh:
            words = [wh, be(person, tense), *subject.words]
        else:
            named = tokens[0] in PRONOUNS and len(tokens) == 1
            words = [PRONOUNS[tokens[0]][1]] if named else subject.words
        words = [*words, *([negation] if negation else []), *(leftovers if predicate else [])]
        if please:
            words[-1] += ","
            words.append("please")
        return words, "?" if wh or question else ".", not subject.proper, bool(wh) and not negation and not leftovers

    lowerable = not (subject and subject.proper)
    if predicate == "verb":
        third, past, _ = verb_forms(base)
        if wh and subject is None:
            words = [wh, *finite(base, "3s", tense, negation, modal, already), *body]
        elif wh or question:
            helper = modal or ("will" if tense == "future" else do(person, tense))
            words = [*([wh] if wh else []), helper, *subject.words, *([negation] if negation else []), base, *body]
            lowerable = True
        elif subject is None:
            words = [*(["do", "not"] if negation == "not" else [negation] if negation else []), base, *body]
        else:
            words = [*subject.words, *finite(base, person, tense, negation, modal, already), *body]
    else:
        if modal or tense == "future":
            copula = [modal or "will", *([negation] if negation else []), "be"]
            if modal == "can" and negation == "not":
                copula = ["cannot", "be"]
        else:
            copula = [be(person, tense), *([negation] if negation else [])]
        if wh or question:
            words = [*([wh] if wh else []), copula[0], *subject.words, *copula[1:], *body]
            lowerable = True
        else:
            words = [*subject.words, *copula, *body]
    words += leftovers
    if adverb:
        if adverb_first:
            words, lowerable = [adverb, *([words[0].lower()] if lowerable else [words[0]]), *words[1:]], True
        else:
            words.append(adverb)
    if please == "front" and predicate == "verb" and not (wh or question) and \
            (tokens[0] == "YOU" or words[0] == base or words[:2] == ["do", "not"]):
        if tokens[0] == "YOU":
            words = words[1:]
        words, lowerable = ["please", *words], True
    elif please:
        words[-1] += ","
        words.append("please")
    return words, "?" if wh or question else ".", lowerable, complete


def split_clauses(tokens):
    """Start a new clause at a pronoun that follows a finished predicate and begins another."""
    clauses, current = [], []
    for index, token in enumerate(tokens):
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        finished = any(kind(t) in {"verb", "adjective"} for t in current)
        wanted = current and current[-1] in {"WANT", "NEED"}
        if token in PRONOUNS and finished and not wanted and following \
                and kind(following) in {"verb", "adjective", "negator", "modal"}:
            clauses.append(current)
            current = []
        current.append(token)
    return [*clauses, current] if current else clauses


def sentence(words, punctuation):
    text = " ".join(words).replace(" ,", ",")
    return text[0].upper() + text[1:] + punctuation


def convert(glosses):
    """Convert recognized glosses to English and report what the grammar had to assume."""
    spoken = [t for t in normalize(glosses) if t != "?"]
    tokens = [t for index, t in enumerate(spoken) if index == 0 or t != spoken[index - 1]]
    if not tokens:
        return Conversion("", True, ())
    if "?" in normalize(glosses):
        tokens.append("?")
    notes, complete = [], True
    if len(tokens) < len(spoken):
        notes.append("merged repeated signs")
    opening, closing = [], []
    while tokens and tokens[0] in INTERJECTIONS and tokens[0] != "PLEASE" and \
            not (tokens[0] == "SORRY" and len(tokens) > 1 and tokens[1] in PRONOUNS and len(tokens) == 2):
        opening.append(tokens.pop(0))
    while len(tokens) > 1 and tokens[-1] in {"THANKYOU", "GOODBYE"}:
        closing.insert(0, tokens.pop())

    parts = []  # (text, joins the next part with a comma)
    for index, gloss in enumerate(opening):
        last = index == len(opening) - 1
        if gloss == "THANKYOU" and last and len(tokens) > 1 and (tokens[0] in POSSESSIVES or tokens[0] == "YOU"):
            thanked = noun_phrase(["YOUR" if tokens[0] == "YOU" else tokens[0], *tokens[1:]], 0)
            if thanked and thanked[1] == len(tokens):
                parts.append(("Thank you for " + " ".join(thanked[0].words) + ".", False))
                tokens = []
                continue
        word = INTERJECTIONS[gloss]
        parts.append((word[0].upper() + word[1:], last and gloss in JOINING and bool(tokens)))
    if tuple(tokens) in FIXED:
        phrase = FIXED[tuple(tokens)]
        parts.append((phrase[0].lower() + phrase[1:] if parts and parts[-1][1] else phrase, False))
    elif tokens:
        for part in split_clauses(tokens):
            words, punctuation, lowerable, parsed = clause(part, notes)
            complete = complete and parsed
            parts.append((sentence(words, punctuation), False))
            if lowerable and len(parts) > 1 and parts[-2][1]:
                text = parts[-1][0]
                parts[-1] = (text[0].lower() + text[1:], False)
    parts += [(INTERJECTIONS[g][0].upper() + INTERJECTIONS[g][1:], False) for g in closing]

    text = ""
    for part, joins in parts:
        ends = part[-1] in ".?!"
        text += part + (", " if joins else " " if ends else ". ")
    return Conversion(text.strip(), complete, tuple(dict.fromkeys(notes)))


def rule_refine(glosses):
    """Dashboard-compatible baseline: ordered glosses in, English text (or None) out."""
    return convert(glosses).text or None
