# NLP and text refinement

Colton Moore's component turns the recognizer's ordered glosses into readable English. It contains a rule-based converter (the baseline), a T5 language model fine-tuned for the same job, a meaning check that stops the model from changing what was signed, and an evaluation that compares them.

On 169 held-out test sentences the rule-based converter matches a reference for 151, fine-tuned T5 for 147, and the combined output the dashboard displays for 161 (95%). T5 without fine-tuning matches 64. The rule-based converter is exact on vocabulary it knows; T5 is better on words it has never seen (21 of 30 against 13 of 30).

![Comparison of the converters on test set A and on real recognizer output](../results/nlp/comparison.png)

## Run it

Install the extra packages once. The base requirements are unchanged.

```bash
python -m pip install -r requirements-nlp.txt
python -m asl_nlp.train          # fine-tunes T5 into data/nlp/t5-asl, about 25 minutes on a laptop CPU
```

The checkpoint is 300 MB, which is over GitHub's file limit, so each machine trains its own. Without a checkpoint the package still works and shows rule-based sentences.

```bash
python app.py --refiner asl_nlp:refine        # dashboard with this component
python -m asl_nlp ME WANT1 WATER              # one sequence, both converters side by side
python -m asl_nlp                             # interactive
python -m asl_nlp.evaluate                    # rebuild results/nlp/
python -m pytest -q tests/test_nlp_refinement.py
```

```text
$ python -m asl_nlp WE TRAVEL TEXAS TOMORROW
Recognized signs : WE TRAVEL TEXAS TOMORROW
Rule-based       : We will travel texas tomorrow.
T5 refined       : We will travel to Texas tomorrow.
Displayed        : We will travel to Texas tomorrow.  [T5, meaning check passed]
```

| Refiner | Behavior |
|---|---|
| `asl_nlp:refine` | Rule-based sentence when the grammar covers every sign (finger-spelled names count as covered). Otherwise the T5 sentence if it passes the meaning check, else the rule-based sentence. |
| `asl_nlp:t5_first` | T5 sentence whenever it passes the meaning check, else the rule-based sentence. |
| `asl_nlp:rule_refine` | Rule-based sentence only. No model is loaded. |

The dashboard keeps showing the raw sign sequence above the English sentence, so both stay visible. The first sentence that needs T5 takes a few seconds while the model loads. Set `ASL_NLP_T5=off` to disable the model, or `ASL_T5_MODEL=<path or hub name>` to use another checkpoint.

## Rule-based converter

`asl_nlp/rules.py` is deterministic and uses the vocabulary in `asl_nlp/lexicon.py` (about 200 glosses, including all 22 dashboard words). It normalizes the recognizer's labels (`WANT1`, `NOTUNDERSTAND`, single finger-spelled letters), merges repeated signs, and then applies these rules:

| ASL pattern | Example | Output |
|---|---|---|
| No copula | `ME HUNGRY` | I am hungry. |
| Negation sign before or after the verb | `ME UNDERSTAND NOT` | I do not understand. |
| Verb chains | `ME WANT1 GO HOME` | I want to go home. |
| Motion verb and place | `ME GO SCHOOL` | I go to school. |
| Topic first | `WATER ME WANT1` | I want water. |
| Pronoun copy marks a yes/no question | `YOU HUNGRY YOU` | Are you hungry? |
| Question word first or last | `YOUR NAME WHAT` | What is your name? |
| Time sign sets the tense | `YESTERDAY SHE GO WORK` | Yesterday she went to work. |
| Finger-spelled name | `ME NAME COLTON` | My name is Colton. |
| Greeting joined to a clause | `NO ME NOT WANT1 HELP` | No, I do not want help. |
| Two clauses | `ME HUNGRY ME WANT1 FOOD` | I am hungry. I want food. |
| Dropped subject with a feeling or state | `WANT1 WATER` | I want water. |
| Unlisted word between subject and object is a verb | `ZED JUGGLE BALLS` | Zed juggles balls. |
| Unlisted word after LIVE, FROM or IN is a place | `ME LIVE AUSTIN` | I live in Austin. |

It never drops a sign. Signs the grammar cannot place stay in the sentence in sign order, and `convert()` reports them along with any assumption it made, such as a first-person subject.

The dashboard's existing `sentence_rules.py` is a stricter grammar that returns nothing when it is unsure. It is unchanged and remains the default when no `--refiner` is given. It appears in the results as "Built-in dashboard grammar".

## T5 refiner

`asl_nlp/t5.py` wraps `google/flan-t5-small` (77 million parameters). Used as downloaded with a three-example prompt, it mostly copies the glosses back, so the model is fine-tuned.

No public corpus matches these glosses. ASLG-PC12, the usual choice, is European Parliament text with machine-generated glosses that keep the verb "be". The training pairs are therefore sampled by `asl_nlp/data.py`: it draws a meaning (subject, tense, polarity, sentence type, predicate) and renders it once as English and once as an ASL-style gloss sequence, with topic fronting, pronoun copy, dropped subjects, repeated signs and label variants. About a third of the names and places in the pairs are random letter strings, so the model learns to copy a finger-spelled word instead of replacing it with a name it knows. The run reported here used 5,971 pairs, 5 epochs, batch 32, learning rate 5e-4 and seed 0, and took 24 minutes on two CPU cores. Validation loss was lowest after epoch 4 (0.078). [Training record](../results/nlp/training.json).

## Meaning check

A language model can write a fluent sentence that says something else. `asl_nlp/guard.py` compares the glosses with a sentence and rejects it when a sign has no word in the sentence, when the sentence has a content word no sign supports, or when negation appears or disappears.

T5 produces four candidate sentences by beam search. The first candidate that passes the check is used. If none passes, the rule-based sentence is shown.

```text
$ python -m asl_nlp ME LIVE DENTON
Recognized signs : ME LIVE DENTON
Rule-based       : I live in Denton.
T5 refined       : I live in Denton.
Displayed        : I live in Denton.  [rule-based]
Note             : T5 first choice rejected: I live in Dallas.
```

The check does not judge grammar. "Do I want you to help me?" passes it.

## Evaluation

`asl_nlp/eval_set.json` holds 208 hand-written gloss sequences with accepted English references: 39 development sentences used while building, and three test sets. A sentence counts as correct when it equals an accepted reference after normalizing case, punctuation and contractions. Words in the "unseen words" group are excluded from the lexicon and from T5's training pairs.

| Test set | Sentences | How it was used |
|---|---|---|
| A (`test`) | 78 | Written before either converter existed. Scored once for the first version; its errors then guided a second round of changes. |
| B (`test2`) | 54 | Written before the second round and scored before and after it. |
| C (`test3`) | 37 | Written before the second round and scored once, after all changes. This is the untouched check. |

Sentences matching a reference, final version:

| System | A (78) | B (54) | C (37) | All (169) |
|---|---|---|---|---|
| Built-in dashboard grammar | 15 | 6 | 5 | 26 |
| Rule-based converter | 71 | 50 | 30 | 151 |
| T5, pretrained only | 32 | 16 | 16 | 64 |
| T5, fine-tuned, first beam | 67 | 47 | 33 | 147 |
| T5, fine-tuned, meaning check | 71 | 49 | 34 | 154 |
| Combined (`asl_nlp:refine`) | 75 | 51 | 35 | 161 |

The same results by kind of sentence, all three sets together:

| System | Dashboard vocabulary (59) | Extended vocabulary (52) | Unseen words (30) | Recognizer artifacts (28) |
|---|---|---|---|---|
| Built-in dashboard grammar | 22 | 2 | 0 | 2 |
| Rule-based converter | 59 | 51 | 13 | 28 |
| T5, pretrained only | 26 | 20 | 2 | 16 |
| T5, fine-tuned, first beam | 54 | 51 | 21 | 21 |
| T5, fine-tuned, meaning check | 57 | 51 | 23 | 23 |
| Combined | 59 | 51 | 23 | 28 |

The second round added candidate selection by the meaning check, random finger-spelled names in the training pairs, modal verbs in the training pairs, and the two unlisted-word rules. On set A the combined output went from 74 to 75 and the rule-based converter from 70 to 71. On set B the combined output stayed at 51 and the rule-based converter went from 47 to 50. Set C has no earlier score.

The rule-based converter takes under 0.1 ms per sentence. T5 takes 105 to 205 ms on two CPU cores, and `refine` only calls it for sequences the grammar does not cover. Outputs for every sentence: [set A](../results/nlp/examples.md), [set B](../results/nlp/examples_test2.md), [set C](../results/nlp/examples_test3.md). Full reports are the `comparison*.json` files in `results/nlp/`.

### Clarity

Both converters produce grammatical English for vocabulary they know. On unseen words the rule-based converter can guess a verb between a subject and an object, but it does not know which nouns take an article and cannot tell a lone unknown verb from a noun: `ME WANT BLENDER` becomes "I want blender." and `SHE DANCE` becomes "She is a dance." T5 gets these right ("I want a blender.", "She dances.").

T5 is weaker on short and repeated input, which is what a partly recognized sentence looks like: `HUNGRY ME` becomes "Am I hungry?" and `YES YES` becomes "Yes, yes."

### Meaning preservation

The rule-based converter kept every sign and every negation in all 169 test sentences, by construction. The first T5 candidate changed the meaning in 10 of 169. After candidate selection and fallback, no displayed sentence failed the check. Pretrained T5 failed it on 11.

### Translation errors

| Error | Example | Output | Source |
|---|---|---|---|
| Invented content | `ME LIVE DENTON` | I live in Dallas. | T5 first candidate. Rejected; the second candidate was correct. |
| Added content | `ME NOT LIKE SCHOOL` | I do not like to go to school. | T5 first candidate. Rejected. |
| Misspelled name | `ME LIVE TULSA` | I live in Tusa. | T5 first candidate. Rejected. |
| Statement read as question | `HUNGRY ME` | Am I hungry? | T5. Passes the check. |
| Wrong structure | `ME WANT1 YOU HELP ME` | Do I want you to help me? | T5 took the repeated `ME` for a question marker. Passes the check. |
| Wrong article | `YOU PLAY VIOLIN YOU` | Do you play a violin? | T5. Passes the check. |
| Unknown word class | `ROHAN YAWN` | Rohan is a yawn. | Rule-based converter. T5 gave "Rohan is Yawn." |
| Missing article | `ME NEED LADDER` | I need ladder. | Rule-based converter. |
| Missing preposition | `HE WORK HOSPITAL` | He works the hospital. | Rule-based converter. |

The combined output is wrong on 8 of 169 sentences: 7 with unseen words, and `HE WORK HOSPITAL`.

### Real recognizer output

`results/vocabulary/sentences.json` holds 97 gloss streams the LSTM produced for the sentence prompts. It recognized 15 exactly and returned nothing for 17. Most of its errors are missed signs, often the first `ME`.

| System | Intended sentence produced | Of those, despite a recognition error | Sentence built from wrong signs | No sentence |
|---|---|---|---|---|
| Built-in dashboard grammar | 15 | 0 | 7 | 75 |
| Rule-based converter | 28 | 13 | 52 | 17 |
| T5, pretrained only | 22 | 8 | 57 | 17 |
| T5, fine-tuned | 28 | 13 | 52 | 17 |
| Combined | 28 | 13 | 52 | 17 |

Reading a missing subject as first person recovers 13 sentences such as `WANT1 WATER`. The cost is that a converter which always answers also writes confident English for wrong input: `LOVE GO HOME` (the recognizer's output for ME GO HOME) becomes "I love to go home." Text refinement cannot repair a wrong sign, so the raw sequence stays on screen and Manual confirmation is the place to catch those. The recognizer reported `LOVE` in 8 of the 97 streams where it was not signed, usually in place of `ME`.

## Limits

- The test sets are small and written by one person. The training pairs come from a grammar, not from signers.
- The rule-based converter and the training-pair generator share a vocabulary file, so T5's in-vocabulary score partly measures how well it learned similar rules. The unseen-word group is the independent comparison, and it has 30 sentences.
- ASL marks questions and negation on the face. The recognizer tracks hands and pose only, so a question without pronoun copy or a question word is rendered as a statement.
- Tense comes only from time signs. `ME GO SCHOOL` is rendered in the simple present.
- The reported checkpoint was trained on CPU. A retrained checkpoint, or one trained on a GPU, will differ slightly.

## Files

| File | Purpose |
|---|---|
| `asl_nlp/lexicon.py` | Vocabulary, English morphology, gloss normalization |
| `asl_nlp/rules.py` | Rule-based converter |
| `asl_nlp/t5.py`, `asl_nlp/train.py` | T5 wrapper and fine-tuning |
| `asl_nlp/guard.py` | Meaning check |
| `asl_nlp/data.py`, `asl_nlp/eval_set.json` | Training-pair generator and evaluation sentences |
| `asl_nlp/evaluate.py` | Comparison report and figure |
| `asl_nlp/__init__.py`, `asl_nlp/__main__.py` | Dashboard entry points and command line |
| `tests/test_nlp_refinement.py` | 59 tests. One needs the T5 weights and one needs the recognizer's packages; both skip when those are missing. |
