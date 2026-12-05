# Video Demo Guide and Speaking Notes

## Desktop demo

Run `python app.py` from the activated project environment. Choose **Start camera** or **Replay video**. The preview keeps its text controls in an adjacent panel. After signing, inspect the accepted raw sequence, undo any incorrect token, and click **Finalize**. Use **Supported signs** to review the alphabet and word groups. The final result can be copied or spoken using macOS speech.

The current desktop profile recognized YOU HUNGRY on the joined validation replay and rendered **“You are hungry.”** Let the hands leave the view briefly between signs and wait for each accepted gloss. Use manual confirmation to inspect uncertain candidates. The OpenCV expanded preset remains available. [Current desktop replay and targeted results](recognition_precision.md#validation-and-test-results) · [Desktop controls and original routing benchmark](unified_recognition.md).

## Expanded recognition modes

Open Terminal on the Mac, change to the checkout, and run `source .venv/bin/activate`. Run `python webcam.py --check-camera`. Both Bahar's Terminal and the latest development check returned a 1920 × 1080 frame. The [camera setup below](#run-the-live-demo) applies to other machines.

| Start command | Model and controls |
|---|---|
| `python webcam.py --preset alphabet` | The original model provides letters A–I. Pause with hands out of view between letters, including repeated letters. Space adds a word boundary. Enter finalizes the spelling. |
| `python webcam.py --preset vocabulary` | The local 17-class model scores isolated words. The status line shows the top prediction and confidence. |
| `python webcam.py --preset expanded --mode sentence` | The 17-class model fills the raw sentence buffer. Enter runs the local English grammar. |
| `python webcam.py --preset improved --mode vocabulary` | The existing five-class checkpoint provides HELLO, NO, SORRY, THANKYOU, and YES in the word interface. |

Use A, W, or S to change mode. Backspace removes the latest accepted token, R or C clears the active draft, and Q quits. Use F to manually confirm a stable candidate. You can also use Space to confirm in vocabulary or sentence mode. Use `--manual-confirm` to make confirmation mandatory. Watch for the recognized token to appear in the transcript before performing the next sign. For a low-confidence result, clear your hands from the frame and try the sign again.

In Sentence Mode, try YOU, then HUNGRY, with hands out of view during the pause. Press Enter after both glosses appear to see “You are hungry.” For the harder rehearsal, perform ME, WANT1, and WATER. The recognizer must accept all three for the local grammar to produce “I want water.” Use `--manual-confirm` if you prefer to approve each stable candidate. The screen reports `ME (I/ME)` as a word candidate. In alphabet mode `I` is the letter. Review the sign choice and rendition with a fluent signer before recording the presentation.

To use Colton's component once available, add `--refiner colton_module:refine`. Sentence mode passes a copy of the accepted gloss list, adapting an initial ME to I and WANT1 to WANT for the English interface. Raw labels stay visible for correction. The local grammar handles a limited set of clauses and leaves the raw display available for unsupported syntax. Use `--raw` to skip English refinement.

For a prerecorded exercise, add `--video /path/to/consented-paused-signs.mp4 --headless`. If you have downloaded the validation clips for local research use, the following builds an explicitly joined rehearsal with neutral frames between the authentic isolated recordings. Keep the resulting video local.

```bash
python vocabulary_replay.py YOU HUNGRY --out data/research/rehearsal_you_hungry.mp4
python webcam.py --preset expanded --video data/research/rehearsal_you_hungry.mp4 --headless
```

The verified rehearsal accepted `YOU HUNGRY` and emitted “You are hungry.” If the replay file already exists, run the second command directly.

For startup checks, use `python webcam.py --preset expanded --check-model` or `python webcam.py --preset alphabet --check-model`. See the [expanded results and presentation outline](expanded_recognition.md).

## Run the live demo

1. On macOS, open **Finder → Applications → Utilities → Terminal**. Change to your checkout and activate the Python 3.12 environment. The path below is for Bahar's Mac. On another Mac, use its checkout path and follow the [installation steps](../README.md#install).

   ```bash
   cd '/Users/baharozer/Documents/New project/CSCE-4201-Intro_To_AI'
   source .venv/bin/activate
   python webcam.py --check-camera
   ```

2. If macOS asks for camera access, click **Allow** or **OK**. If you previously declined, open **Apple menu → System Settings → Privacy & Security → Camera** and enable **Terminal**. If you launch the demo from an IDE's terminal, enable the app that macOS lists for that terminal. Quit and reopen the app if macOS requests it, activate the environment again, and rerun the camera check. If the app is absent from the Camera list, run the check from the desktop Terminal to trigger its first request. For a second camera, try `python webcam.py --check-camera --camera 1` and use the same `--camera 1` flag for the live demo. A successful check prints the frame dimensions and immediately releases the camera. [Apple camera permissions guide](https://support.apple.com/en-us/102437).
3. Choose a model. The improved preset requires the local checkpoint described [below](#reproduce-the-five-class-checkpoint). Verify its output label order first.

   | Model | Model check | Live demo |
   |---|---|---|
   | Original 14-class LSTM | `python webcam.py --preset original --check-model` | `python webcam.py --preset original` |
   | Improved five-class BiLSTM | `python webcam.py --preset improved --check-model` | `python webcam.py --preset improved` |

   Both model checks should show input shape `(30, 225)` and a finite prediction from a synthetic landmark probe. The five output labels must appear in this order: `HELLO, NO, SORRY, THANKYOU, YES`. The original labels follow [the bundled mapping](../model.labels.json). The preview window identifies the selected model.
4. Keep your shoulders and hands in view and complete one isolated sign at a time. Give the 30-frame buffer time to fill. By default the live loop predicts every five frames and accepts a gloss after three matching predictions at or above 0.65 confidence. Lower your hands between signs so the detector can rearm. Focus the preview and press `c` to clear or `q` to quit. Live inference uses a rolling native-rate window. Offline evaluation resamples each complete clip to 30 frames.

## Prerecorded rehearsal

For a no-camera rehearsal, use a local recording that you have permission to use. This sends frames through the webcam recognition loop and logs accepted glosses. Tell the audience when you use replay.

```bash
python webcam.py --preset improved --video /path/to/consented-clip.mp4 --headless
```

The original course HELLO clip also works for an original-preset rehearsal. Check reuse and display permission before showing any recording.

```bash
demo_dir=$(mktemp -d)
unzip -j archive_fastzip.zip HELLO_clip2.avi -d "$demo_dir"
python webcam.py --preset original --video "$demo_dir/HELLO_clip2.avi" --headless
```

Both presets accepted HELLO in local replay. The improved replay used 54 frames from a validation clip. A later development check confirmed that the Mac returns a physical camera frame. Verify access on the machine you will present from.

## Reproduce the five-class checkpoint

The original checkpoint ships as `model.keras`. The existing five-class checkpoint on Bahar's Mac is `data/research/citizen_run/hand_bilstm.keras`, with ordered labels and a hash recorded by its validation run. Each teammate can build their own copy using the publisher's download and a local environment. Keep recordings, signer identifiers, landmarks, and trained weights local while any permission to share them is unresolved. [Microsoft ASL Citizen dataset terms](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/).

After installing the dependencies, run these commands from a fresh checkout with the branch's code. The download selects the recorded five-class subset from the publisher's archive. Preparation preserves the publisher's signer-disjoint partitions and checks for exact duplicates. The CPU run uses a fixed seed and selects on validation before evaluation opens the held-out test.

```bash
python citizen_subset.py fetch
python research_data.py
python research_experiment.py tune --run data/research/citizen_run
python research_experiment.py evaluate --run data/research/citizen_run \
  --report data/research/citizen_teammate_report
python webcam.py --preset improved --check-model
```

If the data and landmarks are already present, start at `tune` and choose unused paths to preserve the frozen run. For example, use `--run data/research/citizen_repro_check` for both experiment commands and `--run-dir data/research/citizen_repro_check` for the improved preset. Use an unused `--report` path. Training writes the selected checkpoint, matching label sidecar, and `selection.json` in the run directory. Keep those files together. The preset uses the hash recorded by each local run. Keras archives can have different hashes after retraining even when their results match.

On the tested M2, a second fit from the prepared arrays selected the same BiLSTM at epoch 65. Its test metrics and selected training history matched the committed JSON byte for byte. Dependency or platform changes can affect numerical reproducibility. Expected metrics and the selected configuration are in the [five-class report](signer_disjoint_experiment.md).

## Connect Colton's English refiner

Place Colton's importable module in the project environment. In this example the module is named `colton_module`.

```bash
python webcam.py --preset improved --refiner colton_module:refine
python webcam.py --preset original --refiner colton_module:refine
```

The callable receives a copy of the ordered uppercase gloss list, for example `["HELLO", "YES"]`, and returns a nonempty English string or `None` to keep just the raw display. The recognizer passes literal label tokens such as `THANKYOU` and preserves legitimate repeats. If the callable raises an error, the live loop prints the error and keeps the raw display. The demo runs without `--refiner` when the component is unavailable.

The improved preset passed `["HELLO"]` to an integration-test callable and displayed its returned `Hello.` Colton's implementation was unavailable for this check. To rehearse the final integration once it is available, run both commands, verify the raw and refined outputs for single signs and short sequences, and check that NO and YES retain their intended meaning. Include a letter sequence under the original preset.

## Slides for Bahar's contribution

### 1. Two experiments with different vocabularies

*I developed the recurrent classifiers, rebuilt the evaluation, and integrated recognition with the webcam and text handoff.*

| | Original course experiment | ASL Citizen follow-up |
|---|---|---|
| Vocabulary | 14 classes, including A–I | HELLO, NO, SORRY, THANKYOU, YES |
| Train / validation / test | 14 / 0 / 13 clips | 76 / 18 / 59 clips |
| Test independence | Separate recordings, signer identity unknown | 11 test signers held out from both development splits |
| Accuracy | 38.46% (5/13) | 94.92% (56/59) |
| Macro F1 | 0.3095 | 0.9423 |

Speaker cue. The inherited split reused the same recordings across validation and test. I switched to whole recordings and removed a duplicate H test clip, leaving 13 tested classes in the original experiment.

### 2. From the webcam to a gloss

*MediaPipe landmarks go into a 30-frame window. The compact BiLSTM uses handshape and wrist motion to score the five signs.*

[Live pipeline SVG](../results/presentation/live_pipeline.svg) · [Live pipeline PNG](../results/presentation/live_pipeline.png) · [BiLSTM architecture SVG](../results/presentation/bilstm_architecture.svg) · [BiLSTM architecture PNG](../results/presentation/bilstm_architecture.png)

Speaker cue. I computed palm-relative handshape and wrist motion inside the Keras model. Both presets use the same upstream normalization and can pass stable raw glosses to Colton's text refiner.

### 3. Model selection before the held-out test

*I compared four candidates on four validation signers and froze the selected BiLSTM at epoch 65.*

[BiLSTM learning curves SVG](../results/presentation/bilstm_learning_curves.svg) · [BiLSTM learning curves PNG](../results/presentation/bilstm_learning_curves.png)

Speaker cue. The two BiLSTMs tied on validation macro F1 and accuracy. Validation loss selected the augmented version. This experiment did not isolate an augmentation benefit.

### 4. Five signs, 59 held-out recordings

| Model on the same ASL Citizen test clips | Correct | Accuracy |
|---|---:|---:|
| Validation-selected five-class BiLSTM | 56/59 | 94.92% |
| Nearest centroid | 22/59 | 37.29% |
| Original LSTM restricted to the five benchmark labels | 9/59 | 15.25% |

[Same-test accuracy SVG](../results/presentation/same_test_accuracy.svg) · [Same-test accuracy PNG](../results/presentation/same_test_accuracy.png) · [Five-class confusion matrix](../results/citizen/confusion_matrix.png) · [Original confusion matrix](../results/confusion_matrix.png)

Speaker cue. All three BiLSTM mistakes were swaps between NO and YES. The 95% signer-bootstrap interval was 90.0%–98.4% on this benchmark. Model architecture, training source, and vocabulary differed between the two recurrent classifiers.

### 5. Live demo and remaining coverage

*Show a stable HELLO prediction and the raw gloss. Show English refinement if the team's component is installed.*

Speaker cue. The project can demonstrate both vocabularies today. The next full-vocabulary result needs the independent signer cohort in the [recording plan](recording_plan.md).
