"""Shared vocabulary and English morphology for the gloss converters.

Glosses are the upper-case labels produced by the recognizer (``ME``, ``WANT1``,
``NOTUNDERSTAND``) plus finger-spelled words, which arrive as one upper-case token.
"""

import re

# gloss -> (subject form, object form, possessive form, agreement class)
PRONOUNS = {
    "ME": ("I", "me", "my", "1s"), "I": ("I", "me", "my", "1s"),
    "YOU": ("you", "you", "your", "2"),
    "WE": ("we", "us", "our", "pl"), "US": ("we", "us", "our", "pl"),
    "THEY": ("they", "them", "their", "pl"), "THEM": ("they", "them", "their", "pl"),
    "HE": ("he", "him", "his", "3s"), "SHE": ("she", "her", "her", "3s"),
    "IT": ("it", "it", "its", "3s"),
}
POSSESSIVES = {"MY": "my", "YOUR": "your", "OUR": "our", "THEIR": "their", "HIS": "his", "HER": "her"}

IRREGULAR = {  # base -> (third person, past, -ing)
    "go": ("goes", "went", "going"), "have": ("has", "had", "having"),
    "eat": ("eats", "ate", "eating"), "drink": ("drinks", "drank", "drinking"),
    "see": ("sees", "saw", "seeing"), "know": ("knows", "knew", "knowing"),
    "understand": ("understands", "understood", "understanding"),
    "feel": ("feels", "felt", "feeling"), "come": ("comes", "came", "coming"),
    "give": ("gives", "gave", "giving"), "make": ("makes", "made", "making"),
    "teach": ("teaches", "taught", "teaching"), "think": ("thinks", "thought", "thinking"),
    "forget": ("forgets", "forgot", "forgetting"), "buy": ("buys", "bought", "buying"),
    "read": ("reads", "read", "reading"), "sleep": ("sleeps", "slept", "sleeping"),
    "meet": ("meets", "met", "meeting"), "drive": ("drives", "drove", "driving"),
    "stop": ("stops", "stopped", "stopping"), "sit": ("sits", "sat", "sitting"),
    "run": ("runs", "ran", "running"), "write": ("writes", "wrote", "writing"),
    "tell": ("tells", "told", "telling"), "find": ("finds", "found", "finding"),
    "lose": ("loses", "lost", "losing"), "pay": ("pays", "paid", "paying"),
    "take": ("takes", "took", "taking"), "bring": ("brings", "brought", "bringing"),
    "leave": ("leaves", "left", "leaving"), "say": ("says", "said", "saying"),
    "do": ("does", "did", "doing"), "get": ("gets", "got", "getting"),
    "swim": ("swims", "swam", "swimming"), "sing": ("sings", "sang", "singing"),
    "win": ("wins", "won", "winning"), "ride": ("rides", "rode", "riding"),
    "plan": ("plans", "planned", "planning"), "shop": ("shops", "shopped", "shopping"),
}

# gloss -> English base form. Verbs marked stative describe the signer's state, so a
# missing subject is read as first person instead of as a command.
VERBS = {g: g.lower() for g in """WANT NEED LIKE LOVE HELP GO UNDERSTAND KNOW HAVE EAT DRINK SEE
    LEARN WORK PLAY STUDY READ SLEEP MEET FEEL LIVE COME GIVE MAKE TEACH SIGN PRACTICE WAIT
    CALL THINK REMEMBER FORGET BUY COOK WATCH VISIT WALK DRIVE STOP START FINISH WASH CLEAN
    OPEN CLOSE ASK USE TRY ENJOY MISS""".split()}
STATIVE = {"WANT", "NEED", "LIKE", "LOVE", "UNDERSTAND", "KNOW", "HAVE", "FEEL", "REMEMBER",
           "FORGET", "THINK", "MISS", "ENJOY"}
TAKES_INFINITIVE = {"WANT", "NEED", "LIKE", "LOVE", "TRY", "START", "FORGET", "LEARN"}
MOTION = {"GO", "COME", "WALK", "DRIVE"}
MODALS = {"CAN": "can", "WILL": "will", "MUST": "must", "SHOULD": "should"}

ADJECTIVES = {g: g.lower() for g in """HUNGRY THIRSTY HAPPY SAD GOOD BAD TIRED SICK FINE READY
    BUSY LATE DEAF HEARING COLD HOT NICE EXCITED ANGRY SCARED BORED SORRY NERVOUS CONFUSED
    LOST FULL""".split()}

# gloss -> (English noun, article used for a bare mention, preposition after a motion verb)
NOUNS = {
    "WATER": ("water", "", ""), "FOOD": ("food", "", ""), "HELP": ("help", "", ""),
    "HOME": ("home", "", ""), "SCHOOL": ("school", "", "to"), "WORK": ("work", "", "to"),
    "CLASS": ("class", "", "to"), "STORE": ("store", "the", "to"),
    "BATHROOM": ("bathroom", "the", "to"), "HOSPITAL": ("hospital", "the", "to"),
    "LIBRARY": ("library", "the", "to"), "PARK": ("park", "the", "to"),
    "BED": ("bed", "", "to"), "CHURCH": ("church", "", "to"),
    "RESTAURANT": ("restaurant", "a", "to"), "FAMILY": ("family", "", ""),
    "FRIEND": ("friend", "a", ""), "MORNING": ("morning", "the", ""), "NAME": ("name", "a", ""),
    "BOOK": ("book", "a", ""), "TEACHER": ("teacher", "a", ""), "STUDENT": ("student", "a", ""),
    "MOTHER": ("mother", "", ""), "FATHER": ("father", "", ""), "BROTHER": ("brother", "a", ""),
    "SISTER": ("sister", "a", ""), "BABY": ("baby", "a", ""), "DOG": ("dog", "a", ""),
    "CAT": ("cat", "a", ""), "COFFEE": ("coffee", "", ""), "MILK": ("milk", "", ""),
    "TEA": ("tea", "", ""), "MONEY": ("money", "", ""), "TIME": ("time", "", ""),
    "DOCTOR": ("doctor", "a", ""), "CAR": ("car", "a", ""), "PHONE": ("phone", "a", ""),
    "HOUSE": ("house", "a", ""), "JOB": ("job", "a", ""), "MOVIE": ("movie", "a", ""),
    "ASL": ("ASL", "", ""), "ENGLISH": ("English", "", ""), "MATH": ("math", "", ""),
    "MUSIC": ("music", "", ""), "GAME": ("game", "a", ""), "HOMEWORK": ("homework", "", ""),
    "BREAKFAST": ("breakfast", "", ""), "LUNCH": ("lunch", "", ""), "DINNER": ("dinner", "", ""),
    "PIZZA": ("pizza", "", ""), "APPLE": ("apple", "an", ""), "BREAD": ("bread", "", ""),
    "GRANDMOTHER": ("grandmother", "", ""), "GRANDFATHER": ("grandfather", "", ""),
    "UNCLE": ("uncle", "an", ""), "AUNT": ("aunt", "an", ""), "COUSIN": ("cousin", "a", ""),
    "SON": ("son", "a", ""), "DAUGHTER": ("daughter", "a", ""), "HUSBAND": ("husband", "a", ""),
    "WIFE": ("wife", "a", ""), "BOSS": ("boss", "a", ""), "NEIGHBOR": ("neighbor", "a", ""),
}
PLACES = {g for g, (_, _, preposition) in NOUNS.items() if preposition} | {"HOME"}
OWNED = {"NAME", "FAMILY", "FRIEND", "MOTHER", "FATHER", "BROTHER", "SISTER", "BABY", "DOG", "CAT",
         "TEACHER", "DOCTOR", "CAR", "PHONE", "HOUSE", "JOB", "HOMEWORK", "BOOK", "GRANDMOTHER",
         "GRANDFATHER", "UNCLE", "AUNT", "COUSIN", "SON", "DAUGHTER", "HUSBAND", "WIFE", "BOSS", "NEIGHBOR"}

TIMES = {"NOW": ("now", None), "TODAY": ("today", None), "TONIGHT": ("tonight", None),
         "TOMORROW": ("tomorrow", "future"), "LATER": ("later", "future"),
         "YESTERDAY": ("yesterday", "past")}
QUESTION_WORDS = {"WHAT": "what", "WHERE": "where", "WHO": "who", "WHEN": "when", "WHY": "why",
                  "HOW": "how"}
INTERJECTIONS = {"HELLO": "hello", "YES": "yes", "NO": "no", "SORRY": "sorry",
                 "THANKYOU": "thank you", "GOODBYE": "goodbye", "PLEASE": "please"}
NEGATORS = {"NOT", "NO", "NEVER", "DONT", "CANNOT"}
PREPOSITIONS = {"FROM": "from", "IN": "in", "AT": "at", "WITH": "with", "FOR": "for"}
ALIASES = {"THANK": "THANKYOU", "THANKS": "THANKYOU", "BYE": "GOODBYE", "HI": "HELLO",
           "MOM": "MOTHER", "DAD": "FATHER", "DONT": "NOT", "TOILET": "BATHROOM"}

VOWELS = "aeiou"


def verb_forms(base):
    """Return (third person, past, -ing) for an English verb."""
    if base in IRREGULAR:
        return IRREGULAR[base]
    if base.endswith(("s", "sh", "ch", "x", "o")):
        third = base + "es"
    elif base.endswith("y") and base[-2] not in VOWELS:
        third = base[:-1] + "ies"
    else:
        third = base + "s"
    if base.endswith("e"):
        past, progressive = base + "d", base[:-1] + "ing"
    elif base.endswith("y") and base[-2] not in VOWELS:
        past, progressive = base[:-1] + "ied", base + "ing"
    else:
        past, progressive = base + "ed", base + "ing"
    return third, past, progressive


def be(person, tense="present"):
    if tense == "future":
        return "will be"
    if tense == "past":
        return "was" if person in {"1s", "3s"} else "were"
    return {"1s": "am", "3s": "is"}.get(person, "are")


def do(person, tense="present"):
    return "did" if tense == "past" else "does" if person == "3s" else "do"


def normalize(glosses):
    """Canonical gloss list: upper case, no variant digits or separators, negation split."""
    tokens = []
    for gloss in glosses:
        token = re.sub(r"[^A-Z0-9?]", "", str(gloss).upper())
        token = re.sub(r"(?<=[A-Z])\d+$", "", token)
        token = ALIASES.get(token, token)
        if not token:
            continue
        if token.startswith("NOT") and token[3:] in VERBS:
            tokens += ["NOT", token[3:]]
        else:
            tokens.append(token)
    return join_letters(tokens)


def join_letters(tokens):
    """Join runs of single finger-spelled letters into one word (C O L T O N -> COLTON)."""
    joined, run = [], []
    for token in [*tokens, ""]:
        if len(token) == 1 and token.isalpha():
            run.append(token)
            continue
        joined += ["".join(run)] if len(run) > 1 else run
        run = []
        if token:
            joined.append(token)
    return joined


def kind(token):
    """Coarse part of speech of a normalized gloss."""
    for name, table in (("pronoun", PRONOUNS), ("possessive", POSSESSIVES), ("modal", MODALS),
                        ("time", TIMES), ("question", QUESTION_WORDS),
                        ("interjection", INTERJECTIONS), ("adjective", ADJECTIVES),
                        ("verb", VERBS), ("noun", NOUNS), ("preposition", PREPOSITIONS)):
        if token in table:
            return name
    return "negator" if token in NEGATORS else "unknown"
