# Paused sign sequences and English refinement

The project now has three interaction modes over isolated-sign models. Alphabet mode uses the letter outputs of the frozen course LSTM. Vocabulary and Sentence modes default to a 17-class ASL Citizen checkpoint. Sentence mode accepts separated signs, accumulates their glosses, and renders supported clauses in English after the signer finalizes the draft. The five-class checkpoint and both original-mode commands retain their earlier scope.

## Implemented vocabulary

| Checkpoint or mode | Supported class codes |
|---|---|
| Original LSTM, alphabet view | A, B, C, D, E, F, G, H, I |
| Frozen five-class BiLSTM | HELLO, NO, SORRY, THANKYOU, YES |
| Expanded 17-class vocabulary | GO, HELP, HOME, HUNGRY, LIKE, LOVE, ME, NEED, NOT, NOTUNDERSTAND, PLEASE, SCHOOL, THIRSTY, UNDERSTAND, WANT1, WATER, YOU |

There are 22 lexical codes across the two word checkpoints and nine letter codes across the project. A single checkpoint never exposes all 31 simultaneously. NOTUNDERSTAND is an extra benchmark label outside the requested 39-word list. WANT1 is one source variant of WANT. We kept WANT2 separate. ME is the first-person lexical pronoun and becomes “I” or “me” by grammatical role. Alphabet letter I has its own mode. Use the publisher's prompt variant when demonstrating each model. [Microsoft catalog and ASL-LEX mapping](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-description/) · [RIT/NTID guide to ASL pronouns](https://www.rit.edu/ntid/sites/rit.edu.ntid/files/slpi/SLPI_NB_S6.pdf).

The priority word FOOD has no exact ASL Citizen gloss in the inspected release. EAT is a separate sign. The remaining requests are WE, THEY, EAT, DRINK, KNOW, FOOD, FRIEND, FAMILY, GOODBYE, GOOD MORNING, GOOD, BAD, HAPPY, SAD, WHAT, WHERE, HOW, and WHO. Several appear in the publisher catalog, including WE, FAMILY and numbered variants of THEY, EAT, DRINK, WHAT, and HOW. They were outside this priority training scope. GOOD MORNING can be a GOOD → MORNING sequence, as annotated in Épée. [Épée gloss annotations](https://huggingface.co/datasets/CLERC-DATA/epee).

Letters J–Z are pending. Of those, J and Z need real motion recordings. The others can be tested with single-frame handshape features when a suitable image cohort with reliable signer IDs is available. The original alphabet view is a temporal checkpoint evaluated in the 14-class course experiment. It has no standalone signer-disjoint alphabet result.

## Dataset checks

| Source | Finding and use |
|---|---|
| ASL Citizen v1.0 | Consented, research-use isolated videos with official signer partitions. The 17-class corpus uses only exact source gloss IDs. The 209 planned final clips come from the same official signer pool as the previous five-class test, with distinct gloss IDs and recordings. All earlier test examples were outside this experiment. For known and out-of-vocabulary evaluation, splits follow Microsoft’s grouping. Signer IDs, video hashes and normalized landmark hashes are checked. |
| WLASL v0.3 and MS-ASL | Isolated signs with signer metadata and upstream video dependencies. WLASL lists seven J entries with distinct signer IDs and no exact Z. A joint corpus would need label, source, and signer verification before any split. Neither was merged into the expanded set. |
| SignAlphaSet v3 | The dynamic archive contains A–Z and five words. The previous audit identified all 28 matching course clips as byte-identical. The archive lacks an individual capture-to-signer manifest. The static snapshots do not establish J or Z trajectories. |
| Surrey/Exeter ASL Finger Spelling Dataset A | The publisher documents five signer-organized captures and 24 static classes. The 2,246,539,027-byte source tar.bz2 is sequentially compressed. A bounded HTTP request received 1.8 MB in 30 seconds and timed out. The Kaggle repack lists its license as Unknown. No independent static model was trained on this archive. |
| ASL Alphabet and FSboard | The ASL Alphabet snapshot catalog does not establish an independent signer grouping for the images reviewed. FSboard is consented connected fingerspelling with phrase-level labels. It would require a separate character-sequence model and evaluation. |
| CLERC Épée v0.4 | CC BY-NC-SA 4.0, published body and hand keypoints for independently recorded connected signing. Four verified recordings have two or more annotated glosses entirely within our supported word vocabulary after mapping lexical I to ME. This is a separate end-to-end diagnostic. |

[ASL Citizen terms](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/) · [WLASL](https://github.com/dxli94/WLASL) · [MS-ASL](https://www.microsoft.com/en-us/download/details.aspx?id=100121) · [SignAlphaSet v3](https://doi.org/10.17632/8fmvr9m98w.3) · [Surrey/Exeter catalogue](https://empslocal.ex.ac.uk/people/staff/np331/index.php?section=FingerSpellingDataset) · [Kaggle mirror](https://www.kaggle.com/datasets/mrgeislinger/asl-rgb-depth-fingerspelling-spelling-it-out) · [ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) · [FSboard paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Georg_FSboard_Over_3_Million_Characters_of_ASL_Fingerspelling_Collected_via_CVPR_2025_paper.pdf) · [CLERC Épée dataset](https://huggingface.co/datasets/CLERC-DATA/epee).

## Reproduce the expanded run

Use the repository's Python 3.12 environment and a macOS desktop terminal. Each teammate acquires the clips from Microsoft for eligible research use and trains their own checkpoint. Original checkpoints and the earlier test reports are separate. Keep videos, participant identifiers, processed landmarks, and checkpoint weights in the ignored `data/research/` directory.

```bash
python vocabulary_data.py catalog
python vocabulary_data.py fetch
python vocabulary_data.py fetch-other
python research_data.py --manifest data/research/vocabulary/manifest.json \
  --labels research/labels_vocabulary.json --out data/research/vocabulary_landmarks \
  --workers 2 --tracking-frames 24
python research_data.py --manifest data/research/vocabulary_other/manifest.json \
  --labels research/labels_vocabulary_other.json --out data/research/vocabulary_other_landmarks
python research_experiment.py tune --data data/research/vocabulary_landmarks \
  --run data/research/vocabulary_run
python sentence_eval.py freeze
python research_experiment.py evaluate --data data/research/vocabulary_landmarks \
  --run data/research/vocabulary_run --report data/research/vocabulary_reproduced
python sentence_eval.py evaluate --report data/research/vocabulary_reproduced/sentences.json
python epee_benchmark.py fetch
python epee_benchmark.py evaluate --report data/research/vocabulary_reproduced/epee_diagnostic.json
python webcam.py --preset expanded --check-model
```

Use fresh paths when rerunning an experiment. The training script writes immutable run selection metadata and a Keras checkpoint with its label sidecar. The operating point binds validation-selected acceptance settings to the checkpoint hash. The webcam reads it automatically for expanded presets. Use `--run-dir` for an alternate local run and pass the corresponding `--run` to both evaluation commands.

## Method

MediaPipe decodes up to 24 uniformly spaced **source** frames per vocabulary clip and rescales the tracked time series to 30 model steps. This retains genuine temporal movement from the independent recordings. Wrist positions, palm-scale handshape, velocity, presence and selected pose landmarks are inputs to the hand-motion models. All models use the shared shoulder normalization and the 30 × 225 tensor. The experiment compares the compact body-normalized LSTM, hand-motion LSTM, and hand-motion BiLSTM with and without augmentation. Train with seed 4201, two TensorFlow CPU threads, batch size 8, and a maximum 75 epochs per candidate. Train-only augmentation varies position, scale and timing. The candidate and epoch are selected using validation data. The earlier frozen model cannot score the 17 vocabulary labels. The same-test reference is nearest centroid trained on the new training set.

The live segmenter waits for hands to enter the frame, resamples the bounded landmark buffer for prediction, and checks confidence and recent agreement. Six absent-hand frames close a segment. The final prediction must agree with the recent evidence for the token to be appended. The next segment can produce the same token. Manual mode lets the signer explicitly accept a stable candidate. The operating point is frozen using the validation clips and six other lexical classes. Unknown-sign rejection is a confidence filter and can accept out-of-vocabulary signs with high confidence.

Sentence mode holds raw glosses and generates English with a compositional grammar for pronouns, common verbs, adjectives, destination phrases, simple requests and negation. Unknown syntax leaves the raw glosses available. Colton's module can use the unchanged optional `module:function` contract. The application retains raw tokens and checks for loss of explicit negation markers in external output. This lexical check cannot establish semantic equivalence. The latest fetched repository had no Colton implementation.

## Test protocols

The isolated classifier scores each untouched test recording once. Paused sequence evaluation concatenates already recorded landmark clips from a single held-out signer for each eligible prompt, inserting 12 no-hand frames between clips. A clip can recur in different prompts. The sequences are synthetic tests for the pause-and-accept workflow. The Épée diagnostic instead plays uncut, independently recorded streams from a separate source. Épée uses a different extraction process and lacks some Holistic pose points. The converter preserves viewpoint, pose and hand slots and leaves unavailable pose points zeroed. Its tiny subset estimates neither continuous ASL performance nor the quality of general English translation.

## Held-out recognition results

The publisher partitions yielded 243 training clips from 24 signers, 67 validation clips from five signers and 208 usable test clips from 11 signers. One LOVE clip in training and one THIRSTY clip in test had no usable hand landmarks. The 17-class test reuses the publisher's earlier 11-person test cohort. Its paths, video hashes and landmark hashes had zero overlap with the frozen five-class test. The auxiliary unknown-sign corpus covered six classes and contributed 22 validation and 30 test clips. [Split and exclusion counts](../results/vocabulary/dataset.json).

| Candidate | Selected epoch | Validation accuracy | Validation macro F1 |
|---|---:|---:|---:|
| Shoulder-normalized LSTM | 70 | 61.19% | 0.5897 |
| Hand-motion LSTM, 40 units | 29 | **94.03%** | **0.9455** |
| Hand-motion BiLSTM, 32 units per direction | 27 | 91.04% | 0.9119 |
| Hand-motion BiLSTM without augmentation | 53 | 89.55% | 0.8988 |

The validation-selected LSTM has 23,577 parameters and a 353,878-byte checkpoint. It trained in 35.8 s on the M2 CPU. A single `30 × 225` model window took 32.8 ms median and 37.5 ms at the 95th percentile in the evaluation run. These timings exclude camera capture, MediaPipe extraction and the time spent signing. [Validation configurations](../results/vocabulary/validation.json) · [Accuracy curves](../results/vocabulary/training_accuracy.png) · [Loss curves](../results/vocabulary/training_loss.png).

| Model on the same 208 usable test clips | Correct | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Hand-motion LSTM | 173 | **83.17%** | **0.8673** | **0.8286** | **0.8325** |
| Nearest centroid | 43 | 20.67% | 0.2509 | 0.2076 | 0.1794 |

Counting the failed test extraction as incorrect yields 173/209, or 82.78%. The 95% signer-bootstrap interval for classifier accuracy was 75.98%–90.23%. LIKE was the weakest class by recall, with five of its 12 clips classified as HUNGRY. HUNGRY had 11 correct predictions across 12 references and precision of 0.48 because other classes were also predicted as HUNGRY. The 14-class course result of 38.46% and frozen five-class result of 94.92% use different test recordings and vocabulary. [Full per-class precision, recall and F1](../results/vocabulary/metrics.json) · [Confusion matrix](../results/vocabulary/confusion_matrix.png) · [Same-test comparison](../results/vocabulary/vocabulary_accuracy.svg).

## Held-out sequence and English results

The operating point selected on validation uses confidence 0.95, a six-frame minimum segment, two agreeing predictions two frames apart, and six absent-hand frames to close a segment. At that operating point, the live segmenter accepted 117 of 208 usable isolated test clips and got 109 correct. It rejected 17 of 30 unknown-sign test clips. This leaves 13 accepted unknown-sign clips. Recognition of an isolated, pretrimmed clip measures a different stage from acceptance of a live segment.

| Protocol | Exact gloss match | Token errors | English |
|---|---:|---|---|
| Synthetic paused streams from held-out ASL Citizen clips | 15/97 (15.46%) | 50.00% word error rate. 12 substitutions, 118 deletions, zero insertions across 260 reference tokens. | 15/97 matched the predefined English rendering. The grammar returned text for 22/97. |
| Uncut Épée diagnostic from two source signers | 0/4 | 14 deletions across 14 reference tokens. | No English output because no tokens were accepted. |

Paused streams took 438.4 ms median compute time after landmark extraction. Exact English matches measure agreement with the predefined rule rendering. No human fluency or meaning-preservation rating has been collected. The largest failure mode is missed signs, especially when the segmenter cannot separate hand transitions or accumulate sufficient evidence. Épée is a different recording source with different landmarks. Signer identity correspondence across the corpora was unavailable. Its four source phrases and keypoint annotations are attributed to CLERC under CC BY-NC-SA 4.0. [All paused attempts and recognition errors](../results/vocabulary/sentences.json) · [Épée diagnostic](../results/vocabulary/epee_diagnostic.json) · [CLERC source and license](https://huggingface.co/datasets/CLERC-DATA/epee).

| Requested wording | Benchmark glosses | Exact matches | Verified output on a matching attempt |
|---|---|---:|---|
| I want water. | ME WANT1 WATER | 3/11 | I want water. |
| I need help. | ME NEED HELP | 2/11 | I need help. |
| I love you. | ME LOVE YOU | 1/11 | I love you. |
| I am hungry. | ME HUNGRY | 1/11 | I am hungry. |
| I am thirsty. | ME THIRSTY | 1/10 | I am thirsty. |
| I like food. | ME LIKE FOOD | No attempt | FOOD unavailable |
| I am going home. | ME GO HOME | 2/11 | I go home. |
| I am going to school. | ME GO SCHOOL | 1/11 | I go to school. |
| Please help me. | PLEASE HELP ME | 3/11 | Please help me. |
| I don't understand. | ME NOTUNDERSTAND | 1/10 | I do not understand. |
| Where is my home? | WHERE MY HOME | No attempt | WHERE and MY unavailable |
| I am happy. | ME HAPPY | No attempt | HAPPY unavailable |
| Thank you for your help. | THANKYOU YOUR HELP | No attempt | THANKYOU is on the five-word preset. YOUR is unavailable. |
| Hello, how are you? | HELLO HOW YOU | No attempt | HELLO is on the five-word preset. HOW is unavailable. |
| I need food. | ME NEED FOOD | No attempt | FOOD unavailable |

The gloss sequences are evaluation prompts. A fluent signer should review the signing and glosses for a public demonstration. Three webcam-path rehearsals used joined ASL Citizen validation video. The 164-frame YOU HUNGRY replay recognized both signs and rendered “You are hungry.” The 234-frame PLEASE HELP ME replay omitted ME and rendered “Please help.” The 239-frame ME WANT1 WATER replay omitted ME and left the English field empty. Alphabet mode recognized C on a 29-frame legacy course replay. The camera probe read a 1920 × 1080 live frame. An interactive signing trial from the webcam remains a separate check. [Exact demo commands](demo_guide.md#expanded-recognition-modes).

## Presentation slides

| Slide | Copy for the slide | Speaker cue and asset |
|---|---|---|
| 1. Recognition and English refinement | MediaPipe turns a video stream into landmarks. The model proposes one gloss per paused sign. The signer can edit and finalize the sequence. | Show the raw tokens before the English. [Pipeline diagram](../results/vocabulary/paused_sentence_pipeline.svg) |
| 2. Vocabulary and signer separation | 17 word classes. 243 training clips, 67 validation clips and 208 usable test clips. Eleven test signers held out. | Explain that the expanded test reused the publisher's test signer cohort and excluded the five-class recordings. [Class counts](../results/vocabulary/class_distribution.png) |
| 3. Motion-aware recurrent model | Palm-relative handshape, body context and wrist movement. A 40-unit LSTM won validation at epoch 29. | Compare the four validation candidates and explain why validation decided the winner. [Training accuracy](../results/vocabulary/training_accuracy.png) · [Training loss](../results/vocabulary/training_loss.png) |
| 4. Alphabets and words | Alphabet mode exposes A–I from the legacy checkpoint. The expanded word model distinguishes first-person ME from letter I. | J and Z require a new temporal benchmark. Say which word checkpoint is running. |
| 5. Model results | On the same 208 clips, the LSTM scored 83.17% compared with 20.67% for nearest centroid. | Point to LIKE → HUNGRY as a repeat error. Report the earlier experiments separately. [Comparison graph](../results/vocabulary/vocabulary_accuracy.svg) · [Confusion matrix](../results/vocabulary/confusion_matrix.png) |
| 6. Paused signs and a sentence | The paused benchmark yielded 15/97 exact sequences. Example accepted glosses ME WANT1 WATER rendered as “I want water.” | Identify the example as a successful synthetic held-out attempt. Explain that the grammar waits for sufficient signs and abstains on unsupported sequences. |
| 7. Live demo and next experiment | Try YOU, then HUNGRY. Show the raw transcript and press Enter. | The joined validation replay rendered “You are hungry.” Explain that none of the four uncut Épée streams were recognized. Collect independent letter-motion and complete sentence recordings next. |

## Implementation inventory

- [vocabulary_data.py](../vocabulary_data.py), [research_data.py](../research_data.py) and the [label file](../research/labels_vocabulary.json) handle acquisition, signer partitions and landmark preparation.
- [demo_models.py](../demo_models.py), [webcam.py](../webcam.py) and [webcam_modes.py](../webcam_modes.py) load compatible weights and expose the three modes.
- [sequence_mode.py](../sequence_mode.py) manages token acceptance and editing. [sentence_rules.py](../sentence_rules.py) provides the compositional grammar and adapts the optional external callable.
- [sentence_eval.py](../sentence_eval.py) freezes and measures the paused system. [epee_benchmark.py](../epee_benchmark.py) measures cross-corpus uncut signing. [vocabulary_replay.py](../vocabulary_replay.py) assembles local validation rehearsal clips.
- [Regression tests](../tests/test_sequence_mode.py) cover rejection, pauses, repeat tokens, editing, model labels, grammar and the external NLP interface. [Results and figures](../results/vocabulary) contain aggregate outputs. The trained checkpoint is in the local ignored vocabulary run directory.

The final suite passed 63 tests with 16 dependency deprecation warnings using `python -m pytest -q test.py tests`. The original checkpoint and the earlier five-class checkpoint retained their pre-expansion SHA-256 hashes. The tracked earlier evaluation artifacts were preserved.
