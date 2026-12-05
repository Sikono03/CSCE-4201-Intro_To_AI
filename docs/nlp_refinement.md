# NLP and text refinement

Colton Moore's component turns the recognizer's ordered glosses into readable English. It contains a rule-based converter (the baseline), a T5 language model fine-tuned for the same job, a meaning check that stops the model from changing what was signed, and an evaluation that compares them.

On 78 held-out test sentences the rule-based converter matches a reference for 70, fine-tuned T5 for 68, and the combined output the dashboard displays for 74. T5 without fine-tuning matches 32. The rule-based converter is exact on vocabulary it knows; T5 is better on words it has never seen (6 of 10 against 2 of 10).

![Comparison of the converters on test sentences and on real recognizer output](../results/nlp/comparison.png)

## Run it

Install the extra packages once. The base requirements are unchanged.

```bash
python -m pip install -r requirements-nlp.txt
python -m asl_nlp.train          # fine-tunes T5 into data/nlp/t5-asl, about 30 minutes on a laptop CPU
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
Rule-based       : We will be a travel a texas tomorrow.
T5 refined       : We will travel to Texas tomorrow.
Displayed        : We will travel to Texas tomorrow.  [T5, meaning check passed]
```

| Refiner | Behavior |
|---|---|
| `asl_nlp:refine` | Rule-based sentence when the grammar covers every sign. Otherwise the T5 sentence if it passes the meaning check, else the rule-based sentence. |
| `asl_nlp:t5_first` | T5 sentence whenever it passes the meaning check, else the rule-based sentence. |
| `asl_nlp:rule_refine` | Rule-based sentence only. No model is loaded. |

The dashboard keeps showing the raw sign sequence above the English sentence, so both stay visible. The first sentence that needs T5 takes a few seconds while the model loads. Set `ASL_NLP_T5=off` to disable the model, or `ASL_T5_MODEL=<path or hub name>` to use another checkpoint.

## Rule-based converter

`asl_nlp/rules.py` is deterministic and uses the vocabulary in `asl_nlp/lexicon.py` (about 190 glosses, including all 22 dashboard words). It normalizes the recognizer's labels (`WANT1`, `NOTUNDERSTAND`, single finger-spelled letters), merges repeated signs, and then applies these rules:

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

It never drops a sign. Signs the grammar cannot place stay in the sentence in sign order, and `convert()` reports them along with any assumption it made, such as a first-person subject.

The dashboard's existing `sentence_rules.py` is a stricter grammar that returns nothing when it is unsure. It is unchanged and remains the default when no `--refiner` is given. It appears in the results as "Built-in dashboard grammar".

## T5 refiner

`asl_nlp/t5.py` wraps `google/flan-t5-small` (77 million parameters). Used as downloaded with a three-example prompt, it mostly copies the glosses back, so the model is fine-tuned.

No public corpus matches these glosses. ASLG-PC12, the usual choice, is European Parliament text with machine-generated glosses that keep the verb "be". The training pairs are therefore sampled by `asl_nlp/data.py`: it draws a meaning (subject, tense, polarity, sentence type, predicate) and renders it once as English and once as an ASL-style gloss sequence, with topic fronting, pronoun copy, dropped subjects, repeated signs and label variants. The run reported here used 5,975 pairs, 6 epochs, batch 32, learning rate 5e-4 and seed 0, and took 29 minutes on two CPU cores. Validation loss was lowest after epoch 4 (0.0315) and 0.0341 at the end, so 4 epochs would do. [Training record](../results/nlp/training.json).

## Meaning check

A language model can write a fluent sentence that says something else. `asl_nlp/guard.py` compares the glosses with a sentence and rejects it when a sign has no word in the sentence, when the sentence has a content word no sign supports, or when negation appears or disappears. A rejected T5 sentence is replaced by the rule-based one.

```text
$ python -m asl_nlp ME LIVE DENTON
Rule-based       : I live denton.
T5 refined       : I live in Dallas.
Displayed        : I live denton.  [rule-based, T5 failed the meaning check]
Note             : T5 sentence rejected: dropped DENTON, added 'dallas'
```

The check does not judge grammar. "Do you can sign?" passes it.

## Evaluation

`asl_nlp/eval_set.json` holds 117 hand-written gloss sequences with accepted English references. The 39 development sentences were used while building. The 78 test sentences were written before either converter existed and were scored once, after all tuning. Words in the "unseen words" group are excluded from the lexicon and from T5's training pairs. A sentence counts as correct when it equals an accepted reference after normalizing case, punctuation and contractions.

| System | All (78) | Dashboard vocabulary (30) | Extended vocabulary (26) | Unseen words (10) | Recognizer artifacts (12) | chrF | Median time |
|---|---|---|---|---|---|---|---|
| Built-in dashboard grammar | 15 | 13 | 1 | 0 | 1 | 0.19 | under 0.1 ms |
| Rule-based converter | 70 | 30 | 26 | 2 | 12 | 0.96 | under 0.1 ms |
| T5, pretrained only | 32 | 15 | 8 | 1 | 8 | 0.76 | 253 ms |
| T5, fine-tuned | 68 | 28 | 25 | 6 | 9 | 0.96 | 179 ms |
| T5, fine-tuned, meaning check | 68 | 28 | 25 | 6 | 9 | 0.96 | 141 ms |
| Combined (`asl_nlp:refine`) | 74 | 30 | 26 | 6 | 12 | 0.98 | 140 ms |

Times are per sentence on two CPU cores. The combined timing is from the evaluation, which runs both converters on every sentence. In the dashboard, `refine` skips T5 for sequences the grammar covers. [Every output](../results/nlp/examples.md) · [Full report](../results/nlp/comparison.json).

### Clarity

Both converters produce grammatical English for vocabulary they know. The rule-based converter breaks down on unknown words because it cannot tell an unknown verb from a noun: `SHE DANCE` becomes "She is a dance." and `ME RIDE BIKE` becomes "I am a ride a bike." T5 gets these right ("She dances.", "I ride a bike.") and supplies the article in "I want a hamburger."

### Meaning preservation

The rule-based converter kept every sign and every negation in all 78 test sentences, by construction. Fine-tuned T5 changed the meaning in 2 of 78, and the meaning check caught both. Pretrained T5 failed the check on 8.

### Translation errors

| Error | Example | Output | Source |
|---|---|---|---|
| Invented content | `ME LIVE DENTON` | I live in Dallas. | T5 replaced an unseen place with one from training. Caught by the meaning check. |
| Dropped sign | `ME NERVOUS TEST` | I am nervous. | T5. Caught by the meaning check. |
| Statement read as question | `THIRSTY ME` | Am I thirsty? | T5. Not caught. |
| Wrong structure | `ME WANT1 YOU HELP ME` | Do I want you to help me? | T5 took the repeated `ME` for a question marker. Not caught. |
| Wrong grammar | `YOU CAN SIGN YOU` | Do you can sign? | T5. Not caught. |
| Unknown word class | `TEACHER EXPLAIN HOMEWORK` | The teacher is an explain homework. | Rule-based converter. |
| Missing preposition | `ME NERVOUS TEST` | I am nervous test. | Rule-based converter keeps the sign but cannot link it. |

Remaining errors in the combined output are all on unseen words: 4 of 78.

### Real recognizer output

`results/vocabulary/sentences.json` holds 97 gloss streams the LSTM produced for the sentence prompts. It recognized 15 exactly and returned nothing for 17. Most of its errors are missed signs, often the first `ME`.

| System | Intended sentence produced | Of those, despite a recognition error | Sentence built from wrong signs | No sentence |
|---|---|---|---|---|
| Built-in dashboard grammar | 15 | 0 | 7 | 75 |
| Rule-based converter | 28 | 13 | 52 | 17 |
| T5, fine-tuned | 26 | 11 | 54 | 17 |
| Combined | 28 | 13 | 52 | 17 |

Reading a missing subject as first person recovers 13 sentences such as `WANT1 WATER`. The cost is that a converter which always answers also writes confident English for wrong input: `LOVE GO HOME` (the recognizer's output for ME GO HOME) becomes "I love to go home." Text refinement cannot repair a wrong sign, so the raw sequence stays on screen and Manual confirmation is the place to catch those. The recognizer reported `LOVE` in 8 of the 97 streams where it was not signed, usually in place of `ME`.

## Limits

- The test set is small and written by one person. The training pairs come from a grammar, not from signers.
- The rule-based converter and the training-pair generator share a vocabulary file, so T5's in-vocabulary score partly measures how well it learned similar rules. The unseen-word group is the independent comparison, and it has 10 sentences.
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
| `tests/test_nlp_refinement.py` | 55 tests, none of which needs the T5 weights |
