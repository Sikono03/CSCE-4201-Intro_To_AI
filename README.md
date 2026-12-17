# AI-Based American Sign Language Recognition

[![CI](https://github.com/Sikono03/CSCE-4201-Intro_To_AI/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Sikono03/CSCE-4201-Intro_To_AI/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-red)
![MediaPipe](https://img.shields.io/badge/MediaPipe-green)

A real-time, constrained-vocabulary American Sign Language (ASL) recognition and translation system combining computer vision, LSTM/BiLSTM neural networks, and natural language processing.

Developed as a three-person AI course project at the **University of North Texas**, the system converts webcam-based sign recognition into readable English through an interactive Qt desktop application.

## Performance Highlights

| Experiment | Result |
| --- | --- |
| 5-sign BiLSTM, held-out signers | **94.92% accuracy (56/59)** |
| 17-sign LSTM, held-out clips | **83.17% accuracy (173/208)** |
| Combined NLP refinement | **95.3% reference match (161/169 sentences)** |
| GitHub Actions, December 14, 2026 | **151 passed, 2 skipped** |

These results represent separate experiments and do not measure unrestricted, end-to-end ASL translation accuracy.

![ASL Recognition Desktop Application](results/unified/studio.png)

## Key Features

- Real-time webcam recognition and recorded-video replay.
- MediaPipe-based landmark extraction and sequence classification.
- Confidence-aware LSTM/BiLSTM recognition.
- Optional fine-tuned FLAN-T5 sentence refinement.
- Background inference with a responsive Qt interface.
- Local inference without cloud API dependencies.
- Reproducible experiments and automated testing.

## Bahar Ozer — Technical Contributions

- Developed and evaluated LSTM and BiLSTM recognition experiments.
- Implemented letter and word recognition, sequence segmentation, and model routing.
- Built the Qt desktop workflow and integrated the NLP refinement pipeline.
- Added integration tests, replay validation, and experimental documentation.

See the Team Contributions section for the complete distribution of work.

## Architecture

```mermaid
flowchart LR
    A[Webcam or video replay] --> B[OpenCV capture]
    B --> C[MediaPipe Holistic]
    C --> D[30-frame normalized landmark windows<br/>225 features per frame]
    D --> E{Available recognition profile}
    E -->|Fresh clone| F[Bundled 14-label LSTM]
    E -->|Local research artifacts| G[Precision / adapted / paused / routed<br/>LSTM and BiLSTM experts]
    F --> H[Confidence and pause handling]
    G --> H
    H --> I[Editable ordered gloss draft]
    I --> J{English refinement}
    J --> K[Deterministic grammar]
    J --> L[Optional fine-tuned FLAN-T5]
    L --> M[Meaning-preservation guard]
    K --> N[Qt dashboard output]
    M --> N
    I --> N
```

The desktop selects the most capable verified local profile in this order: precision, domain-adapted, pause-first, unified router, then the bundled 14-label model. Larger research checkpoints remain local and are selected only when their profile hashes match the model and label files used during evaluation.

## Technical stack

| Area | Technologies |
| --- | --- |
| Language and runtime | Python 3.12 |
| Vision and landmarks | OpenCV, MediaPipe Holistic |
| Modeling | TensorFlow, Keras, LSTM, BiLSTM, scikit-learn |
| Desktop interface | PySide6 / Qt |
| NLP refinement | Deterministic grammar, PyTorch, Transformers, FLAN-T5-small, SentencePiece |
| Evaluation | NumPy, pytest, Matplotlib, confusion matrices, signer-disjoint and external-video tests |
| Automation | GitHub Actions, headless Qt tests |

## Installation

Use 64-bit Python 3.12. The project was verified locally on an Apple M2 MacBook Air with Python 3.12.13. Windows x64 setup is documented but camera and dashboard behavior have not been verified on Windows hardware.

### macOS or Linux

```bash
git clone https://github.com/Sikono03/CSCE-4201-Intro_To_AI.git
cd CSCE-4201-Intro_To_AI
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-gui.txt
```

### Windows PowerShell

Install the [Microsoft Visual C++ Redistributable required by TensorFlow](https://www.tensorflow.org/install/pip#software-requirements), then run:

```powershell
git clone https://github.com/Sikono03/CSCE-4201-Intro_To_AI.git
cd CSCE-4201-Intro_To_AI
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-gui.txt
```

### Optional NLP dependencies

The deterministic refiner needs no additional packages. Install the T5 dependencies only if you want pretrained or fine-tuned model inference:

```bash
python -m pip install -r requirements-nlp.txt
```

The fine-tuned checkpoint is approximately 300 MB and is intentionally not committed. Train it locally with `python -m asl_nlp.train`; the saved training configuration and reported run are documented in [NLP and text refinement](docs/nlp_refinement.md).

## Quick start

### 1. Verify the bundled model

```bash
python webcam.py --preset original --check-model
```

This loads `model.keras`, validates its input/output shape and label ordering, and runs a finite-score synthetic probe. It does not measure recognition accuracy.

### 2. Launch the desktop

```bash
python app.py
```

A fresh clone falls back to the bundled 14-label model: A–I plus HELLO, NO, SORRY, THANKYOU, and YES. If verified research profiles exist under the ignored `data/research/` directory, the application selects the strongest available profile automatically.

To use Colton Moore's deterministic gloss-to-English refiner without loading T5:

```bash
ASL_NLP_T5=off python app.py --refiner asl_nlp:refine
```

To enable the optional T5 checkpoint when available:

```bash
python app.py --refiner asl_nlp:refine
```

### 3. Use the dashboard

1. Select **Start camera**, or use **Replay video** for a local recording.
2. Keep the upper body and hands visible. Lower the hands between signs to create a pause boundary.
3. Enable **Manual confirmation** when you want to approve each candidate before adding it.
4. Review the raw sequence and grouped letters/words. Use Undo, Clear, or Space as needed.
5. Select **Finalize** to build the English sentence. The raw sequence remains visible for inspection.

For camera permission problems, see [macOS camera access](https://support.apple.com/en-us/102437) or [Windows camera privacy](https://learn.microsoft.com/en-us/windows/apps/develop/camera/camera-privacy-setting).

## Recognition profiles and reproduction

| Profile | What it demonstrates | Repository status |
| --- | --- | --- |
| Bundled 14-label LSTM | Fresh-clone model and desktop smoke path | Checkpoint and labels included |
| Five-word BiLSTM | Signer-disjoint vocabulary recognition | Reproduction steps in [signer-disjoint experiment](docs/signer_disjoint_experiment.md) |
| 17-word LSTM | Expanded vocabulary and held-out signers | Reproduction steps in [expanded recognition](docs/expanded_recognition.md) |
| Pause-first/domain-adapted | Isolated signs and pause-separated sequences | Reproduction steps in [paused recognition](docs/paused_recognition.md) |
| Precision/unified routing | Static letters, word experts, and automatic profile selection | Reproduction steps in [precision](docs/recognition_precision.md) and [unified recognition](docs/unified_recognition.md) |

The larger datasets and checkpoints are not committed because of size, dataset terms, and provenance. Each guide records the expected paths, model hashes, label hashes, and evaluation procedure.

## Verified results

These are separate experiments with different datasets and evaluation conditions; they should not be compared as if they were one leaderboard.

| Experiment | Verified result | Important scope |
| --- | --- | --- |
| [Original 14-label LSTM](docs/bahar_lstm_evaluation_report.md) | 5/13 correct (38.46%) | Original held-out recordings; small dataset |
| [Five-word BiLSTM](docs/signer_disjoint_experiment.md#frozen-held-out-test) | 56/59 correct (94.92%) | 11 held-out signers |
| [17-word LSTM](docs/expanded_recognition.md#held-out-recognition-results) | 173/208 correct (83.17%) | Usable held-out clips |
| [Domain-adapted pause-first model](docs/paused_recognition.md#domain-adaptation-results) | 24/41 isolated signs; 8/21 exact sequences | PopSign holdout |
| [Updated alphabet routing](docs/recognition_precision.md#validation-and-test-results) | 16/46 exact static letters | Fresh ASLLVD video |

### NLP evaluation

Colton's component converts recognized glosses with a deterministic rule baseline and an optional fine-tuned FLAN-T5-small model. A bidirectional meaning check rejects generated sentences that drop signs, add unsupported content, or change negation.

| System | Reference match on 169 held-out sentences | Unseen-word subset (30) |
| --- | --- | --- |
| Rule-based converter | 151/169 (89.3%) | 13/30 |
| T5, pretrained only | 64/169 (37.9%) | 2/30 |
| T5, fine-tuned first beam | 147/169 (87.0%) | 21/30 |
| Combined dashboard output | 161/169 (95.3%) | 23/30 |

On 97 saved recognizer streams, the combined refiner produced the intended English sentence for 28, compared with 15 for the original built-in grammar. This does **not** mean the refiner repaired incorrect signs: it produced sentences from wrong recognizer output in 52 cases, which is why the interface keeps raw glosses visible. See the complete [NLP methodology, outputs, and limitations](docs/nlp_refinement.md).

## Demo commands

```bash
# Compare deterministic and T5 refinement for one gloss sequence
ASL_NLP_T5=off python -m asl_nlp ME WANT1 WATER

# Replay a supported recording without opening the OpenCV preview
python webcam.py --video path/to/recording.mp4 --headless --preset original

# Launch the Qt dashboard directly into a video replay
python app.py --video path/to/recording.mp4
```

The local research demo described in the [desktop guide](docs/demo_guide.md#desktop-demo) recognizes `ME WANT1 WATER`; with `asl_nlp:refine`, the finalized sentence is “I want water.” The demo recording is part of the ignored local research data and is not included in a fresh clone.

## Tests

Run the complete suite from the project root:

```bash
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg python -m pytest -q test.py tests
```

PowerShell:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
$env:MPLBACKEND = "Agg"
python -m pytest -q test.py tests
```

The suite covers dataset preparation, landmark/model contracts, signer-aware splits, recognition profiles, streaming state, pause handling, routing, Qt behavior, NLP rules, T5 candidate guarding, and the bundled-checkpoint fallback. GitHub Actions runs the same headless suite on pushes to `main` and pull requests.

Latest verified local result on Python 3.12.13: **152 passed, 1 skipped**. The skipped test requires the optional local fine-tuned T5 checkpoint.

## Repository map

| Path | Purpose |
| --- | --- |
| `app.py`, `studio_worker.py`, `studio_style.qss` | Qt desktop and background capture/inference |
| `landmarks.py`, `dataset.py`, `extract_landmarks.py` | Shared landmark format and dataset preparation |
| `train_model.py`, `research_models.py`, `unified_train.py` | LSTM/BiLSTM training workflows |
| `predict.py`, `paused_recognition.py`, `precision_recognition.py`, `unified_recognition.py` | Inference, segmentation, expert selection, and streaming |
| `asl_nlp/` | Rule-based and T5 gloss-to-English refinement with meaning checks |
| `tests/`, `test.py` | Automated unit and integration tests |
| `docs/` | Experiment-specific methodology and reproduction guides |
| `results/` | Versioned evaluation summaries and presentation figures |

## Team contributions

This is a three-person course team project. The table describes the contributions supported by the repository history and project documentation; it does not assign one person ownership of the entire application.

| Contributor | Documented contributions |
| --- | --- |
| **Bahar Ozer** | Developed and evaluated LSTM/BiLSTM experiments; implemented unified letter/word recognition, pause-based sequencing and routing; built the Qt desktop workflow; integrated the NLP handoff; added experiment documentation, replay checks, and integration tests. |
| **Colton Moore** | Implemented the rule-based and FLAN-T5 gloss-to-English refiners, synthetic training-pair generation, meaning-preservation guard, evaluation datasets/reports, CLI, and NLP tests. |
| **Sikono Williams Shonibare** | Prepared the original clip dataset and train/validation/test workflow; implemented MediaPipe landmark extraction and the initial webcam/model pipeline. |

## Data, models, and security

- The committed 28-clip archive and 14-label checkpoint support the original course pipeline and fresh-clone smoke tests. The original split is too small for a generalization claim, and validation/test segments come from the same recording.
- Larger research data, generated checkpoints, webcam captures, `.env` files, and local caches are excluded by `.gitignore`.
- Checkpoint loaders validate model shape, label order, and—where research profiles are used—recorded SHA-256 digests.
- The application does not require API keys or transmit camera frames to a cloud service.

## Limitations

- This is a constrained-vocabulary research prototype, not a general ASL translator.
- ASL is a complete language with facial, spatial, and grammatical information that this hand/pose pipeline does not fully model.
- J and Z require motion-specific data and are not part of the 24 static-letter experiments.
- Results vary by signer, camera angle, lighting, occlusion, and how pauses are performed.
- The 14-label bundled dataset is very small and its validation/test construction is not signer independent.
- The T5 training pairs are synthetic, and the held-out English references were written by one project contributor.
- Windows camera/dashboard behavior and real-time latency across hardware have not been benchmarked.
- The repository currently has no explicit open-source license; reuse requires permission from the project contributors.
