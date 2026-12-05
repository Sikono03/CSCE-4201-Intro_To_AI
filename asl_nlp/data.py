"""Synthetic gloss/English pairs for fine-tuning T5, and the hand-written evaluation set.

No public corpus matches the dashboard's conversational glosses (ASLG-PC12, the usual
choice, is parliamentary text with machine-made glosses that keep the copula), so the
training pairs are sampled from a small grammar over everyday vocabulary. Each sample
draws a meaning (subject, tense, polarity, sentence type, predicate), then renders it
twice: once as English and once as an ASL-style gloss sequence with the reorderings
and recognizer artifacts the dashboard produces. Words used by the evaluation set's
out-of-vocabulary items are excluded so those items stay unseen.
"""

import json
import random
from pathlib import Path

from .lexicon import ADJECTIVES, NOUNS, PRONOUNS, be, do, verb_forms

EVAL_SET = Path(__file__).with_name("eval_set.json")
HELD_OUT = {"RIDE", "BIKE", "HAMBURGER", "DANCE", "DENTON", "NURSE", "BASKETBALL", "TRAVEL", "TEXAS",
            "FAVORITE", "COLOR", "TEST", "EXPLAIN", "SOCCER", "CARPENTER", "SHOES", "COLTON", "BAHAR",
            "SIKONO", "PAINT", "FENCE", "PLUMBER", "PLANO", "CLIMB", "MOUNTAIN", "GUITAR", "BAKE", "MUFFINS",
            "SWEATER", "KEISHA", "SNEEZE", "VIOLIN", "NEBRASKA", "SINK", "PHARMACIST", "TULSA", "DRAW",
            "PICTURE", "ROHAN", "YAWN", "BLENDER", "OREGON", "HOCKEY", "KNIT", "SCARF", "LADDER"}

NAMES = """ANNA BEN CARLOS DIANA EMMA FRANK GRACE HENRY IVAN JULIA KEVIN LILY MARIA NOAH OLIVIA PETER
    ROSA SAM TINA OMAR PRIYA WEI YUKI ZOE JAMES SARAH DAVID LAURA ALEX MAYA ETHAN CHLOE RYAN NORA
    LUCAS MIA JACK EVA LEO AMIR AALIYAH ABDUL ADITI AHMED AIKO ALBERTO ANDRE ANJALI ARJUN ASHA BIANCA
    BRANDON CAMILA CHEN DANIEL DEEPAK DMITRI ELENA ELIAS FATIMA FELIX GABRIEL HANA HASSAN HUGO IMANI
    INGRID ISAAC JAMAL JASMINE JIN JORGE KAI KAREN KENJI KOFI LARS LEILA LIAM LUCIA MALIK MARCO MEI
    MIGUEL NADIA NIKHIL NINA OSCAR PABLO PAULA RAJ RAVI RENEE RICO SANJAY SELMA SIMONE SOFIA STEFAN
    TARIQ THEO TOMAS VERA VIKRAM WENDY XAVIER YARA YUSUF ZARA MORGAN TAYLOR JORDAN CASEY RILEY AVERY
    HARPER LOGAN MASON ELLA OWEN NAOMI CALEB IRIS JUDE TESSA""".split()
REGIONS = """DALLAS HOUSTON AUSTIN CHICAGO BOSTON SEATTLE MIAMI CALIFORNIA FLORIDA MEXICO CANADA JAPAN
    FRANCE OHIO LONDON PARIS""".split()

# gloss -> (English, article). Articles: "" mass or proper, "a"/"an" countable, "the" unique.
THINGS = {g: NOUNS[g][:2] for g in """WATER FOOD HELP BOOK COFFEE MILK TEA MONEY TIME CAR PHONE HOUSE JOB
    DOG CAT PIZZA APPLE BREAD""".split()}
THINGS.update({"COMPUTER": ("computer", "a"), "JUICE": ("juice", ""), "SODA": ("soda", ""),
               "UMBRELLA": ("umbrella", "an"), "JACKET": ("jacket", "a"), "TICKET": ("ticket", "a"),
               "PEN": ("pen", "a"), "PAPER": ("paper", ""), "BAG": ("bag", "a"), "CHAIR": ("chair", "a"),
               "MEDICINE": ("medicine", ""), "BLANKET": ("blanket", "a")})
FOODS = {"FOOD": ("food", ""), "PIZZA": ("pizza", ""), "APPLE": ("apple", "an"), "BREAD": ("bread", ""),
         "BREAKFAST": ("breakfast", ""), "LUNCH": ("lunch", ""), "DINNER": ("dinner", ""),
         "CHICKEN": ("chicken", ""), "RICE": ("rice", ""), "SOUP": ("soup", ""), "SALAD": ("salad", "a"),
         "COOKIE": ("cookie", "a"), "BANANA": ("banana", "a"), "EGG": ("egg", "an"), "CHEESE": ("cheese", ""),
         "FISH": ("fish", ""), "CAKE": ("cake", ""), "SANDWICH": ("sandwich", "a")}
DRINKS = {g: THINGS[g] for g in ("WATER", "COFFEE", "MILK", "TEA", "JUICE", "SODA")}
SUBJECTS_OF_STUDY = {"ASL": ("ASL", ""), "ENGLISH": ("English", ""), "MATH": ("math", ""),
                     "SCIENCE": ("science", ""), "HISTORY": ("history", ""), "SPANISH": ("Spanish", ""),
                     "ART": ("art", ""), "MUSIC": ("music", "")}
PLACES = {g: NOUNS[g][:2] for g in """SCHOOL WORK CLASS STORE BATHROOM HOSPITAL LIBRARY PARK BED CHURCH
    HOME""".split()}
PLACES.update({"AIRPORT": ("airport", "the"), "BANK": ("bank", "the"), "BEACH": ("beach", "the"),
               "GYM": ("gym", "the"), "OFFICE": ("office", "the"), "COLLEGE": ("college", ""),
               "ZOO": ("zoo", "the"), "MALL": ("mall", "the"), "KITCHEN": ("kitchen", "the")})
KIN = """MOTHER FATHER BROTHER SISTER FRIEND TEACHER DOCTOR BABY DOG CAT BOSS NEIGHBOR GRANDMOTHER
    GRANDFATHER UNCLE AUNT COUSIN SON DAUGHTER HUSBAND WIFE FAMILY""".split()
JOBS = {"TEACHER": "a", "STUDENT": "a", "DOCTOR": "a", "ENGINEER": "an", "LAWYER": "a", "FARMER": "a",
        "ARTIST": "an", "WRITER": "a", "INTERPRETER": "an", "PROGRAMMER": "a", "MECHANIC": "a",
        "DENTIST": "a", "PILOT": "a", "FRIEND": "a"}
FEELINGS = sorted(set(ADJECTIVES) - {"SORRY", "FINE", "HEARING"}) + """SLEEPY PROUD LONELY WORRIED SURPRISED
    SHY STRONG WEAK TALL YOUNG OLD SMART FUNNY KIND QUIET HEALTHY CALM UPSET CURIOUS""".split()
INTRANSITIVE = """SLEEP WORK STUDY WAIT SIGN COOK WALK DRIVE PLAY READ EAT LAUGH CRY SMILE JUMP SWIM RUN
    SING REST EXERCISE LISTEN UNDERSTAND KNOW REMEMBER""".split()
OBJECTS = {  # verb -> pools its object is drawn from
    "WANT": (THINGS, FOODS, DRINKS), "NEED": (THINGS, DRINKS), "LIKE": (THINGS, FOODS, SUBJECTS_OF_STUDY, "person"),
    "LOVE": (FOODS, SUBJECTS_OF_STUDY, "person"), "HAVE": (THINGS,), "BUY": (THINGS, FOODS),
    "EAT": (FOODS,), "DRINK": (DRINKS,), "COOK": (FOODS,), "MAKE": (FOODS, DRINKS),
    "HELP": ("person",), "CALL": ("person",), "MEET": ("person",), "VISIT": ("person",), "SEE": ("person", THINGS),
    "UNDERSTAND": ("person", SUBJECTS_OF_STUDY), "KNOW": ("person", SUBJECTS_OF_STUDY), "MISS": ("person",),
    "REMEMBER": ("person",), "ASK": ("person",), "TEACH": (SUBJECTS_OF_STUDY,), "LEARN": (SUBJECTS_OF_STUDY,),
    "STUDY": (SUBJECTS_OF_STUDY,), "PRACTICE": (SUBJECTS_OF_STUDY,), "FIND": (THINGS,), "LOSE": (THINGS,),
    "BRING": (THINGS, FOODS), "USE": (THINGS,), "FORGET": (THINGS,), "WASH": (THINGS,), "FIX": (THINGS,),
}
INFINITIVE_HEADS = ["WANT", "NEED", "LIKE", "LOVE", "TRY"]
STATIVE = {"WANT", "NEED", "LIKE", "LOVE", "UNDERSTAND", "KNOW", "HAVE", "MISS", "REMEMBER"}
PERSONAL = [("ME", 6), ("YOU", 4), ("WE", 2), ("THEY", 1.5), ("HE", 1.5), ("SHE", 1.5)]
FIXED = [("GOOD MORNING", "Good morning."), ("HOW YOU", "How are you?"), ("NICE MEET YOU", "Nice to meet you."),
         ("SEE YOU LATER", "See you later."), ("SEE YOU TOMORROW", "See you tomorrow."), ("HELLO", "Hello."),
         ("THANKYOU", "Thank you."), ("YES", "Yes."), ("NO", "No."), ("SORRY", "Sorry."), ("GOODBYE", "Goodbye."),
         ("HELLO HOW YOU", "Hello, how are you?"), ("GOOD NIGHT", "Good night."), ("PLEASE", "Please.")]


def noun_words(entry):
    word, determiner = entry
    return [determiner, word] if determiner else [word]


class Sampler:
    def __init__(self, seed):
        self.rng = random.Random(seed)

    def pick(self, options):
        return self.rng.choice(sorted(options) if isinstance(options, (set, dict)) else list(options))

    def chance(self, probability):
        return self.rng.random() < probability

    def pronoun(self, exclude=None):
        pool = [(g, w) for g, w in PERSONAL if g != exclude]
        return self.rng.choices([g for g, _ in pool], [w for _, w in pool])[0]

    def spelled(self):
        """A made-up finger-spelled word, so the model learns to copy names it has never seen."""
        syllables = self.rng.randint(2, 3)
        word = "".join(self.rng.choice("BCDFGHJKLMNPRSTVWZ") + self.rng.choice("AEIOU") for _ in range(syllables))
        return word + self.rng.choice(["", "", "N", "S", "R", "L"])

    def name(self):
        return self.spelled() if self.chance(0.35) else self.pick(NAMES)

    def region(self):
        return self.spelled() if self.chance(0.4) else self.pick(REGIONS)

    def subject(self):
        """Return (gloss tokens, English words, agreement class)."""
        roll = self.rng.random()
        if roll < 0.62:
            gloss = self.pronoun()
            return [gloss], [PRONOUNS[gloss][0]], PRONOUNS[gloss][3]
        if roll < 0.77:
            name = self.name()
            return [name], [name.capitalize()], "3s"
        if roll < 0.92:
            owner, kin = self.pick(["ME", "YOU", "WE", "HE", "SHE", "THEY"]), self.pick(KIN)
            possessive = PRONOUNS[owner][2]
            marker = possessive.upper() if self.chance(0.7) or owner != "ME" else "ME"
            return [marker, kin], [possessive, kin.lower()], "3s"
        noun = self.pick(["TEACHER", "DOCTOR", "DOG", "CAT", "BABY", "STUDENT"])
        return [noun], ["the", noun.lower()], "3s"

    def person_object(self, subject_gloss):
        roll = self.rng.random()
        if roll < 0.6:
            gloss = self.pronoun(exclude=subject_gloss[0] if len(subject_gloss) == 1 else None)
            return [gloss], [PRONOUNS[gloss][1]]
        if roll < 0.8:
            name = self.name()
            return [name], [name.capitalize()]
        owner = self.pick(["ME", "YOU", "HE", "SHE"])
        kin = self.pick(KIN)
        return [PRONOUNS[owner][2].upper(), kin], [PRONOUNS[owner][2], kin.lower()]

    def object(self, verb, subject_gloss):
        pool = self.pick(OBJECTS[verb])
        if pool == "person":
            return self.person_object(subject_gloss)
        gloss = self.pick(pool)
        return [gloss], noun_words(pool[gloss])

    def verb_phrase(self, subject_gloss):
        """Return (verb gloss tokens, English base verb, complement gloss, complement words)."""
        roll = self.rng.random()
        if roll < 0.45:
            verb = self.pick(OBJECTS)
            if self.chance(0.07):
                return verb, [], []  # the recognizer often misses the object
            gloss, words = self.object(verb, subject_gloss)
            return verb, gloss, words
        if roll < 0.62:
            verb = self.pick(["GO", "GO", "COME", "WALK", "DRIVE"])
            place = self.pick(PLACES)
            word, determiner = PLACES[place]
            words = [word] if place == "HOME" else ["to", *noun_words((word, determiner))]
            return verb, [place], words
        if roll < 0.82:
            head = self.pick(INFINITIVE_HEADS)
            if self.chance(0.2) and head in {"WANT", "NEED"}:
                other, other_words = self.person_object(subject_gloss)
                inner, gloss, words = self.simple_verb(other)
                return head, [*other, inner, *gloss], [*other_words, "to", inner.lower(), *words]
            inner, gloss, words = self.simple_verb(subject_gloss)
            return head, [inner, *gloss], ["to", inner.lower(), *words]
        if roll < 0.9:
            return "LIVE", [region := self.region()], ["in", region.capitalize()]
        if roll < 0.94:
            return "FEEL", [feeling := self.pick(FEELINGS)], [feeling.lower()]
        return self.pick(INTRANSITIVE), [], []

    def simple_verb(self, subject_gloss):
        roll = self.rng.random()
        if roll < 0.5:
            verb = self.pick(sorted(set(OBJECTS) - {"WANT", "NEED", "HAVE", "LIKE", "LOVE"}))
            gloss, words = self.object(verb, subject_gloss)
            return verb, gloss, words
        if roll < 0.8:
            place = self.pick(PLACES)
            word, determiner = PLACES[place]
            return "GO", [place], [word] if place == "HOME" else ["to", *noun_words((word, determiner))]
        return self.pick(INTRANSITIVE[:20]), [], []

    def tense(self):
        """Return (tense, gloss marker, English adverb)."""
        roll = self.rng.random()
        if roll < 0.74:
            marker = self.pick(["NOW", "TODAY", "TONIGHT"]) if self.chance(0.08) else None
            return "present", marker, marker.lower() if marker else None
        if roll < 0.87:
            marker = self.pick(["YESTERDAY", "YESTERDAY", "FINISH"])
            return "past", marker, "yesterday" if marker == "YESTERDAY" else None
        marker = self.pick(["TOMORROW", "TOMORROW", "LATER", "WILL"])
        return "future", marker, None if marker == "WILL" else marker.lower()

    def noisy(self, gloss, first_person_drop=False):
        """Apply the surface variation the recognizer and signer introduce."""
        out = []
        for token in gloss:
            if token == "WANT" and self.chance(0.5):
                token = "WANT1"
            out.append(token)
            if self.chance(0.04):
                out.append(token)
        joined = " ".join(out)
        if "NOT UNDERSTAND" in joined and self.chance(0.6):
            joined = joined.replace("NOT UNDERSTAND", "NOTUNDERSTAND")
        out = joined.split()
        if first_person_drop and out and out[0] == "ME" and len(out) > 1 and self.chance(0.15):
            out = out[1:]
        elif out and out[0] == "ME" and self.chance(0.15):
            out[0] = "I"
        return out

    def statement(self):
        """Sample one clause. Returns (gloss tokens, English sentence)."""
        subject_gloss, subject_words, person = self.subject()
        tense, marker, adverb = self.tense()
        negative = self.chance(0.2)
        kind = self.rng.choices(["verb", "adjective", "noun", "place", "name", "origin"], [58, 22, 8, 4, 4, 4])[0]
        pronoun_subject = len(subject_gloss) == 1 and subject_gloss[0] in PRONOUNS
        mood = self.rng.choices(["statement", "yes-no", "wh", "command"], [66, 14, 12, 8])[0]
        if mood == "yes-no" and not pronoun_subject or mood in {"wh", "command"} and kind in {"name", "origin"}:
            mood = "statement"
        if kind in {"name", "origin", "noun", "place"} and tense != "present":
            tense, marker, adverb = "present", None, None
        modal = never = None
        if kind == "verb" and tense == "present" and marker is None and mood in {"statement", "yes-no"}:
            if self.chance(0.1):
                modal = self.pick(["CAN", "CAN", "SHOULD", "MUST"])
                negative = negative and mood == "statement"
            elif negative and mood == "statement" and self.chance(0.2):
                never = True
        if marker == "FINISH" and kind != "verb":
            marker, adverb = "YESTERDAY", "yesterday"

        if kind == "verb":
            verb, complement_gloss, complement = self.verb_phrase(subject_gloss)
            base = verb.lower()
            third, past, _ = verb_forms(base)
            predicate_gloss = [verb, *complement_gloss]
        elif kind == "adjective":
            feelings = self.rng.sample(FEELINGS, 2 if self.chance(0.1) else 1)
            predicate_gloss = feelings
            complement = [feelings[0].lower()] if len(feelings) == 1 else [feelings[0].lower(), "and", feelings[1].lower()]
        elif kind == "noun":
            job = self.pick(JOBS)
            predicate_gloss = [job]
            complement = [job.lower() + "s"] if person == "pl" else [JOBS[job], job.lower()]
        elif kind == "place":
            place = self.pick(sorted(set(PLACES) - {"BED"}))
            predicate_gloss = [place]
            complement = ["home"] if place == "HOME" else ["at", *noun_words(PLACES[place])]
        elif kind == "name":
            owner = self.pick(["ME", "YOU", "HE", "SHE"])
            name = self.name()
            marker_gloss = PRONOUNS[owner][2].upper() if self.chance(0.5) else owner
            subject_gloss, subject_words, person = [marker_gloss, "NAME"], [PRONOUNS[owner][2], "name"], "3s"
            predicate_gloss, complement = [name], [name.capitalize()]
        else:
            region = self.region()
            predicate_gloss, complement = ["FROM", region], ["from", region.capitalize()]

        if mood == "command":
            if kind != "verb" or verb in STATIVE or verb in {"LIVE", "FEEL"}:
                mood = "statement"
            else:
                polite = self.chance(0.6)
                gloss = [*(["PLEASE"] if polite else []), *(["NOT"] if negative else []), *predicate_gloss]
                words = [*(["please"] if polite else []), *(["do", "not"] if negative else []), base, *complement]
                return self.noisy(gloss), self.finish(words, ".")

        if mood == "wh":
            return self.wh_question(subject_gloss, subject_words, person, tense, marker, adverb)

        # English
        if kind == "verb" and modal:
            auxiliary = ["cannot"] if modal == "CAN" and negative else [modal.lower(), *(["not"] if negative else [])]
            words = [modal.lower(), *subject_words, base, *complement] if mood == "yes-no" else \
                [*subject_words, *auxiliary, base, *complement]
        elif kind == "verb" and never:
            words = [*subject_words, "never", third if person == "3s" else base, *complement]
        elif kind == "verb":
            if mood == "yes-no":
                helper = "will" if tense == "future" else do(person, tense)
                words = [helper, *subject_words, *(["not"] if negative else []), base, *complement]
            elif tense == "future":
                words = [*subject_words, "will", *(["not"] if negative else []), base, *complement]
            elif negative:
                words = [*subject_words, do(person, tense), "not", base, *complement]
            else:
                form = past if tense == "past" else third if person == "3s" else base
                words = [*subject_words, *(["already"] if marker == "FINISH" else []), form, *complement]
        else:
            copula = ["will", *(["not"] if negative else []), "be"] if tense == "future" else \
                [be(person, tense), *(["not"] if negative else [])]
            if mood == "yes-no":
                words = [copula[0], *subject_words, *copula[1:], *complement]
            else:
                words = [*subject_words, *copula, *complement]
        adverb_first = self.chance(0.6)
        if adverb:
            words = [adverb, *words] if adverb_first and mood == "statement" else [*words, adverb]

        # Gloss
        gloss = list(predicate_gloss)
        if modal:
            gloss = [modal, *(["NOT"] if negative else []), *gloss]
            if gloss[:2] == ["CAN", "NOT"] and self.chance(0.5):
                gloss = ["CANNOT", *gloss[2:]]
        elif negative:
            position = 1 if kind == "verb" and not never and self.chance(0.15) else 0
            gloss.insert(position, "NEVER" if never else "NOT")
        if marker == "FINISH":
            gloss = ["FINISH", *gloss] if self.chance(0.5) else [gloss[0], "FINISH", *gloss[1:]]
        elif marker == "WILL":
            gloss = ["WILL", *gloss]
        topicalized = kind == "verb" and len(predicate_gloss) == 2 and mood == "statement" and not negative \
            and marker in {None} and not modal and self.chance(0.08)
        if topicalized:
            gloss = [predicate_gloss[1], *subject_gloss, predicate_gloss[0]]
        else:
            gloss = [*subject_gloss, *gloss]
        if marker and marker not in {"FINISH", "WILL"}:
            if not adverb_first and not topicalized and self.chance(0.25):
                gloss = [*subject_gloss, marker, *gloss[len(subject_gloss):]]  # ME LATER CALL YOU
            else:
                gloss = [marker, *gloss] if adverb_first else [*gloss, marker]
        if mood == "yes-no":
            gloss.append(subject_gloss[0])
        droppable = mood == "statement" and not topicalized and subject_gloss == ["ME"] \
            and (kind == "adjective" or kind == "verb" and verb in STATIVE)
        gloss = self.noisy(gloss, droppable and not marker)
        return gloss, self.finish(words, "?" if mood == "yes-no" else ".")

    def wh_question(self, subject_gloss, subject_words, person, tense, marker, adverb):
        roll = self.rng.random()
        front = self.chance(0.55)
        if tense != "present" and marker in {"FINISH", "WILL"}:
            tense, marker, adverb = "present", None, None
        helper = "will" if tense == "future" else do(person, tense)
        time_gloss = [marker] if marker else []
        time_words = [adverb] if adverb else []
        if roll < 0.3:
            verb = self.pick(["WANT", "NEED", "LIKE", "EAT", "DRINK", "HAVE", "SEE", "BUY", "READ", "STUDY", "COOK"])
            wh, body, words = "WHAT", [*subject_gloss, verb], ["what", helper, *subject_words, verb.lower()]
        elif roll < 0.5:
            verb = self.pick(["LIVE", "WORK", "GO", "STUDY", "SLEEP", "EAT"])
            wh, body, words = "WHERE", [*subject_gloss, verb], ["where", helper, *subject_words, verb.lower()]
        elif roll < 0.62:
            owner = self.pick(["MY", "YOUR", "HIS", "HER", "OUR"])
            thing = self.pick(["PHONE", "BOOK", "CAR", "DOG", "CAT", "BAG", "JACKET", "MOTHER", "FRIEND", "HOME",
                               "HOUSE", "TEACHER"])
            if self.chance(0.4):
                place = self.pick(sorted(set(PLACES) - {"HOME", "WORK", "SCHOOL", "CLASS", "BED", "CHURCH", "COLLEGE"}))
                wh, body, words = "WHERE", [place], ["where", "is", "the", PLACES[place][0]]
            else:
                wh, body, words = "WHERE", [owner, thing], ["where", "is", owner.lower(), thing.lower()]
            time_gloss, time_words = [], []
        elif roll < 0.74:
            feeling = self.pick(FEELINGS)
            wh, body = "WHY", [*subject_gloss, feeling]
            words = ["why", be(person, tense if tense != "future" else "present"), *subject_words, feeling.lower()]
            if tense == "future":
                time_gloss, time_words = [], []
        elif roll < 0.82:
            wh, body, words = "WHO", subject_gloss, ["who", be(person), *subject_words]
            time_gloss, time_words = [], []
        elif roll < 0.9:
            verb = self.pick(["GO", "WORK", "STUDY", "EAT", "SLEEP", "PRACTICE"])
            wh, body, words = "WHEN", [*subject_gloss, verb], ["when", helper, *subject_words, verb.lower()]
            time_gloss, time_words = [], []
            if tense == "future":
                words[1] = "will"
        elif roll < 0.95:
            owner = self.pick(["YOUR", "HIS", "HER"])
            marker_gloss = owner if self.chance(0.6) else {"YOUR": "YOU", "HIS": "HE", "HER": "SHE"}[owner]
            wh, body, words = "WHAT", [marker_gloss, "NAME"], ["what", "is", owner.lower(), "name"]
            time_gloss, time_words = [], []
        else:
            wh, body, words = "HOW", [*subject_gloss, "FEEL"], ["how", helper, *subject_words, "feel"]
        gloss = [wh, *body, *time_gloss] if front else [*body, *time_gloss, wh]
        return self.noisy(gloss), self.finish([*words, *time_words], "?")

    @staticmethod
    def finish(words, punctuation):
        text = " ".join(words)
        return text[0].upper() + text[1:] + punctuation

    def fragment(self):
        """One or two signs on their own, which is what a partly recognized sentence looks like."""
        roll = self.rng.random()
        if roll < 0.3:
            gloss, text = self.pick(FIXED)
            if self.chance(0.25) and gloss not in {"HELLO", "HELLO HOW YOU", "PLEASE"}:
                opener = self.pick(["HELLO", "THANKYOU", "YES"])
                joined = f"Thank you. {text}" if opener == "THANKYOU" else f"{opener.capitalize()}, {text[0].lower()}{text[1:]}"
                return [opener, *gloss.split()], joined
            return self.noisy(gloss.split()), text
        if roll < 0.45:
            pool = self.pick([THINGS, FOODS, DRINKS, PLACES, SUBJECTS_OF_STUDY])
            gloss = self.pick(pool)
            return [gloss], self.finish([pool[gloss][0]], ".")
        if roll < 0.55:
            gloss = self.pronoun()
            return [gloss], self.finish([PRONOUNS[gloss][1]], ".")
        if roll < 0.65:
            name = self.name()
            return [name], name.capitalize() + "."
        if roll < 0.8:
            verb = self.pick(sorted(set(OBJECTS) | set(INTRANSITIVE) | {"GO", "COME"}))
            return self.noisy([verb]), self.finish(["I", verb.lower()] if verb in STATIVE else [verb.lower()], ".")
        if roll < 0.9:
            feeling = self.pick(FEELINGS)
            return [feeling], f"I am {feeling.lower()}."
        owner, thing = self.pick(["YOUR", "YOU"]), self.pick(["HELP", "TIME", "FOOD", "COFFEE", "BOOK", "WATER", "DINNER"])
        return ["THANKYOU", owner, thing], f"Thank you for your {thing.lower()}."

    def pair(self):
        roll = self.rng.random()
        if roll < 0.1:
            return self.fragment()
        gloss, text = self.statement()
        lowered = text if text.split()[0] in {"I"} or text.split()[0].upper() in NAMES else text[0].lower() + text[1:]
        if roll < 0.14:
            word = self.pick(["HELLO", "YES", "NO", "SORRY", "THANKYOU"])
            if word == "THANKYOU":
                return [word, *gloss], "Thank you. " + text
            return [word, *gloss], f"{word.capitalize()}, {lowered}"
        if roll < 0.18 and text.endswith("."):
            return [*gloss, "PLEASE"], text[:-1] + ", please."
        if roll < 0.21:
            return [*gloss, "THANKYOU"], text + " Thank you."
        if roll < 0.29:
            other, other_text = self.statement()
            return [*gloss, *other], f"{text} {other_text}"
        if roll < 0.31:
            owner, thing = self.pick(["YOUR", "YOU"]), self.pick(["HELP", "TIME", "FOOD", "COFFEE", "BOOK"])
            return ["THANKYOU", owner, thing], f"Thank you for your {thing.lower()}."
        return gloss, text


def synthetic_pairs(count, seed=0):
    """Return ``count`` unique (gloss string, English) pairs with no held-out vocabulary."""
    sampler, pairs = Sampler(seed), {}
    while len(pairs) < count:
        gloss, text = sampler.pair()
        if not HELD_OUT.intersection(gloss):
            pairs.setdefault(" ".join(gloss), text)
    return list(pairs.items())


def load_eval(split=None):
    """Hand-written evaluation items: glosses, accepted references, category and split."""
    items = json.loads(EVAL_SET.read_text())
    return [item for item in items if split is None or item["split"] == split]
