# CSCE-4201-Intro_To_AI

## AI-Based Sign Language Recognition

### Desktop application

```bash
source .venv/bin/activate
python -m pip install -r requirements-gui.txt
python app.py
```

Click **Start camera**. The desktop app automatically routes supported letters and word signs, then shows the draft and English output beside the preview. The **Landmarks** overlay starts enabled. Pause briefly with hands out of view to separate signs. **Manual confirmation** requires you to approve each candidate. The OpenCV commands below remain available.

The latest recognition profile combines the existing word model with a hand-shape classifier and a motion expert for SORRY, ME, HUNGRY and THIRSTY. [Targeted evaluation and reproduction guide](docs/recognition_precision.md).

The desktop comparison used a new cross-source benchmark. The hybrid routed more annotated signs correctly than the single joint model, while both missed most signs in connected signing. Use the desktop app as a paused-sign prototype. [Launch and reproduction guide](docs/unified_recognition.md) · [Held-out results](results/unified/benchmark.json) · [Desktop preview](results/unified/studio.png).

The pause-first backend waits for a finished gesture before it scores the whole sign. On a second PopSign holdout of four untouched signers, domain-adapted training improved from 9/41 to 24/41 correct isolated signs, and from 0/21 to 8/21 exact assembled paused sequences. Word error rate fell from 80.33% to 34.43% against the pause-first specialists on the same cohort. The app loads the validated adapted checkpoint when installed. These results cover paused word signs from a limited vocabulary. [Recognition reliability report and reproduction instructions](docs/paused_recognition.md).

### Paused alphabet, word, and sentence modes

```bash
python webcam.py --check-camera
python webcam.py --preset alphabet
python webcam.py --preset vocabulary
python webcam.py --preset expanded --mode sentence
```

Alphabet mode uses the original model's A–I outputs. Vocabulary and sentence mode use a separate 17-class word model. In sentence mode, lower your hands out of view between signs, then press Enter to finalize. The screen keeps the accepted glosses alongside the output of the local English grammar. Use `--manual-confirm` to confirm stable tokens with F and `--raw` for glosses alone. The local model files can be reproduced from the publisher's data. [Expanded experiment and class coverage](docs/expanded_recognition.md) · [Expanded webcam walkthrough](docs/demo_guide.md#expanded-recognition-modes).

The expanded LSTM reached **83.17%** isolated-sign accuracy and **0.8325** macro F1 on 208 usable clips from 11 held-out signers. The pause-and-accept workflow produced **15/97** exact sequences on joined held-out clips. Its local validation video rehearsal recognized `YOU HUNGRY` and rendered “You are hungry.” [Benchmark protocols and results](docs/expanded_recognition.md#held-out-sequence-and-english-results).

The project retains two earlier experiments alongside the 17-class vocabulary model. The original LSTM covers 14 signs. The frozen five-class BiLSTM covers HELLO, NO, SORRY, THANKYOU, and YES. Sikono Williams Shonibare prepared the clips and landmark extractor. Bahar Ozer developed the recurrent models, evaluation, and recognition integration. Colton Moore is responsible for the team's English text refiner.

```text
Video or webcam → MediaPipe Holistic → normalized landmarks → selected Keras model
    → confidence-filtered glosses → raw signs and optional English refinement
```

The frozen LSTM classified **5 of 13** held-out recordings correctly (38.46% accuracy, 0.3095 macro F1). The nearest-centroid baseline also classified 5 correctly (0.2738 macro F1). Each tested class has one recording. Signer and background identities are unavailable. See the [technical report](docs/bahar_lstm_evaluation_report.md) and [demo guide](docs/demo_guide.md).

### Signer-disjoint follow-up

The validation-selected BiLSTM reached **56/59 correct (94.92% accuracy, 0.9423 macro F1)** on 11 held-out ASL Citizen signers across five signs. On the same test clips, nearest centroid reached 37.29% and the frozen original model reached 15.25% when restricted to the five benchmark labels. The original `model.keras` still serves the 14-class demo. No new 14-class accuracy estimate is available. The [follow-up report](docs/signer_disjoint_experiment.md) explains the data and remaining errors.

Videos, participant identifiers, landmark arrays, and five-class experiment weights stay in the ignored `data/research/` directory. The branch contains the original 14-class checkpoint and aggregate [five-class results](results/citizen). Each teammate can review the dataset terms and generate the five-class checkpoint locally with the steps below.

```bash
python citizen_subset.py fetch
python research_data.py
python research_experiment.py tune --run data/research/citizen_run
python research_experiment.py evaluate --run data/research/citizen_run \
  --report data/research/citizen_teammate_report
python webcam.py --preset improved --check-model
```

The download reads selected byte ranges of the publisher's ZIP. Review the [ASL Citizen research terms](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/) before use. The two experiment commands separate validation-based selection from test scoring. Use fresh run and report paths to reproduce an existing experiment, and pass the alternate run path to webcam with `--run-dir`. See the [reproduction guide](docs/demo_guide.md#reproduce-the-five-class-checkpoint) for checkpoint access and verification, and the [recording plan](docs/recording_plan.md) for the full-vocabulary benchmark.

### Install

Use Python 3.12 in a fresh virtual environment. The recorded run used Python 3.12.13 on an Apple M2 CPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`. Use a 64-bit Python build. The project runs on CPU and requires no CUDA, Metal plug-in, or cloud service. The pinned MediaPipe 0.10.21 wheel preserves the shared Holistic API and is available for the tested Python 3.12 arm64 installation.

### Prepare, train, and evaluate

```bash
python dataset.py audit --inherited --data data/processed --report results/inherited_audit.json
python dataset.py prepare --report results/recording_audit.json
python train_model.py
python evaluate_model.py
python -m pytest test.py tests
```

`dataset.py prepare` uses the original project archive and writes a new `data/recording_split/` directory. Specify a fresh `--data` directory to rerun preparation, then pass that path to training and evaluation. It extracts entire clips through `landmarks.py`, with one new MediaPipe tracker per recording. Every array is shaped `(N, 30, 225)` and uses pose, left hand, then right hand in xyz order. Missing groups are zeros. The pose shoulder midpoint and width determine coordinate centering and scaling. The label indices follow the positions in `data/labels.json`.

The experiment keeps clip 1 for training and clip 2 for testing. The duplicate `H_clip2.avi` is excluded from testing. The independent training and test totals are 14 and 13 recordings. The saved weights use a fixed 70-epoch schedule because a complete recording-disjoint validation split is unavailable. The trainer enables validation-based checkpoints, early stopping, and learning-rate reduction when given a prepared split with a disjoint `val` partition and matching manifest. Use `python train_model.py --help` for hyperparameters.

Evaluation writes aggregate and per-class metrics, a confusion matrix, scores for each test clip, an error CSV, training curves, and class and performance plots under [results/](results/). Beside `model.keras`, `model.labels.json` records the exact label order. The compact model ships with the branch. For inference alone, extraction and training can be skipped.

### Run the model

```bash
python webcam.py --preset original --check-model
python webcam.py --preset improved --check-model
python webcam.py --check-camera
python webcam.py --preset original
python webcam.py --preset improved
python predict.py --landmarks data/recording_split/test_X.npy
python predict.py --video /path/to/isolated-sign.avi
```

The model checks print the input shape and ordered labels without opening a camera. The improved preset loads the validation-selected checkpoint and verifies the run hashes and label order. The original `--model model.keras` command also works. See the [macOS setup and live demo](docs/demo_guide.md#run-the-live-demo) for camera permissions. Add `--video /path/to/clip.mp4 --headless` to a preset command to use the same recognition loop with a local recording.

Position the upper body and hands in frame. Pause with hands lowered between signs to rearm repeat recognition. The webcam shows the current sign, confidence, and recent sequence. Press `c` to clear, `q` to quit, and `r` to save a landmark sample locally if the buffer is full. A threshold of 0.65 is an uncalibrated demonstration setting. The model recognizes isolated clips and a small vocabulary. Its webcam window does not solve sign segmentation, unrestricted fingerspelling, or continuous ASL translation.

### English refinement

The webcam can receive `--refiner module:function`. The function takes a copy of the accepted gloss list and returns a nonempty English string. Raw glosses remain available alongside the refined text. If no refiner is installed, the webcam displays the raw gloss list. No Colton implementation was present in the fetched branches, so the actual rule-based/T5 integration and meaning-preservation evaluation remain pending.

See the [integration steps](docs/demo_guide.md#connect-coltons-english-refiner) and the [contribution slides and figures](docs/demo_guide.md#slides-for-bahars-contribution).

### Troubleshooting

- If MediaPipe reports a graphics-service error on macOS, run in a normal terminal with a desktop session. MediaPipe Holistic initializes a graphics context even when processing landmarks on its CPU delegate.
- For a camera-open error, allow camera access for your terminal under macOS Privacy & Security and try `--camera 1`. Use prerecorded inference if a camera is unavailable.
- If evaluation reports a manifest or model hash mismatch, evaluate the bundled model with its original generated inputs, or rerun preparation, training and evaluation in order. Different MediaPipe/platform builds can produce slightly different landmarks.
- Runtime imports, extraction and inference passed on arm64 even though `pip check` flagged MediaPipe’s universal2 wheel as unsupported. The test run emitted dependency deprecation warnings.

## Original dataset and MediaPipe workflow

The original commands below remain available for reproducing the inherited split. That split is retained for auditing and teammate compatibility. Use the full-recording workflow above for the LSTM experiment.

## Part 1: Dataset & MediaPipe

Prepares the ASL clip dataset for the LSTM model: sign selection,
train/val/test split, MediaPipe landmark extraction, and a webcam demo.

### Dataset
`archive_fastzip.zip` contains 28 named clips (`<SIGN>_clipN.avi`), 2 per sign,
for 14 signs: A, B, C, D, E, F, G, H, I, HELLO, NO, SORRY, THANKYOU, YES.

Split (only 2 clips per sign, so clip2 is cut in half by time):
- clip1 -> train
- clip2, first half of frames -> val
- clip2, second half of frames -> test

Each sign therefore has 1 train, 1 val and 1 test sample. This is enough
to test the pipeline, but too small to train a model that generalizes.
Val and test come from the same recording, so accuracy on them will look
better than it would on new signers.

### Setup
Use the installation instructions above. The extractor uses `mp.solutions`.

    python -m venv venv
    venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
    pip install -r requirements.txt

If you only have Python 3.13+, install 3.12 first (for example with
`uv python install 3.12`, then `uv venv venv --python 3.12`, then
`uv pip install -r requirements.txt`).

### Run
Run these from the project folder, in order.

1. **Prepare the dataset** (unzip, pick signs from filenames, split):

       python prep_dataset.py --zip archive_fastzip.zip

   Output: `data/raw/{train,val,test}/<SIGN>/*.avi` and `data/labels.json`

2. **Extract landmarks:**

       python extract_landmarks.py

   Output: `data/processed/{train,val,test}_X.npy` with shape (N, 30, 225)
   and `{train,val,test}_y.npy` with integer labels.
   Existing `.npy` files are reused, so delete `data/processed/` to
   force a full re-extraction.

3. **Webcam test:**

       python webcam.py                      # landmarks + 30-frame buffer
       python webcam.py --model model.keras  # live prediction (once trained)

   Click the video window, then press `r` to save a 30-frame sample to
   `data/webcam/` and `q` to quit. Use `--camera 1` if the wrong camera opens.

4. **Tests:**

       python -m pytest test.py

   All 8 tests should pass once step 2 has been run (the data-consistency
   test is skipped before then).

### Data format (for the LSTM)
- Input shape per sample: `(30, 225)` = 30 frames x (75 landmarks x xyz)
- Landmarks: 33 pose + 21 left hand + 21 right hand; missing = zeros
- Normalized: centered on shoulder midpoint, scaled by shoulder width
- Each video is resampled to exactly 30 frames
- Labels: integer index into `data/labels.json` (alphabetical sign names)
- The webcam uses the same `landmarks.py` functions, so live and
  training data match.

### Files
- `landmarks.py` - shared MediaPipe + normalization code
- `prep_dataset.py` - unzip, label from filename, train/val/test split
- `extract_landmarks.py` - videos -> `.npy` arrays
- `webcam.py` - real-time landmark extraction
- `test.py` - unit tests

### Notes
- MediaPipe prints many `W0000` warnings. They are harmless. To hide them
  in PowerShell, run `$env:GLOG_minloglevel = 2` first.
