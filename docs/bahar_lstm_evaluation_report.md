# LSTM Sign Recognition, Evaluation, and Integration

This document preserves the original 14-class experiment. The [signer-disjoint follow-up](signer_disjoint_experiment.md) covers the five-sign model and the SignAlphaSet provenance audit. The [expanded report](expanded_recognition.md) covers the separate 17-class vocabulary model, paused sentence modes, and independent sequence evaluation.

## Introduction and individual contribution

I developed and evaluated the recurrent classifier for our AI-Based Sign Language Recognition prototype. My work covered dataset auditing, preparation of a recording-level holdout, model training and packaging, comparison with a baseline, error analysis, and integration with Sikono's MediaPipe webcam code. I provided a text-refinement interface for Colton's component. The experiment measures recognition of isolated clips in the available project archive.

## Dataset audit

I began from official `main` at `ffde0654a7c330a815fdb118e943f74ae002f3bd`. The remote Sikono branch had no source implementation beyond its README and archive, and no NLP branch or pull request was visible. The original split, extractor, archive, and labels are retained. The recorded experiment was generated from the archive in the official repository.

The inherited arrays contain 14 samples in each of train, validation, and test. Their feature shapes are `(14, 30, 225)` and labels have shape `(14,)`. The ordered label list maps each aggregate row to its matching per-clip file, with no invalid labels, NaNs, infinities, or exact duplicate feature sequences. All 14 validation recordings also appear in test as the other half of the same `clip2` recording. The test half for F contains an empty landmark sequence.

The new experiment extracts full clips through the shared MediaPipe functions. SHA-256 checks of the archive identified an identical pair, `H_clip1.avi` and `H_clip2.avi`. I retained the training member and excluded the duplicate test member. Full-clip extraction recovered hand landmarks in all 30 sampled frames for the formerly empty F test clip. The recording split has 14 training and 13 test sequences, with no exact raw-video or landmark duplicate across splits. One training recording has hand landmarks in only one sampled frame. Test clips have 13–30 hand-visible frames. Signer identities, recording provenance, and physical background labels are absent, so potential overlap at the signer, background, or near-duplicate level remains unverified. The archive filenames supply the labels. The repository contains no dataset license or original source IDs for those clips.

| Classes | Inherited train / validation / test per class | Experiment train / validation / test per class |
|---|---|---|
| A, B, C, D, E, F, G, HELLO, I, NO, SORRY, THANKYOU, YES | 1 / 1 / 1 | 1 / 0 / 1 |
| H | 1 / 1 / 1 | 1 / 0 / 0 |
| Total | 14 / 14 / 14 | 14 / 0 / 13 |

I investigated external recordings before proceeding with the archive. The official WLASL v0.3 metadata lists exact-name matches for 13 of the 14 classes, with no exact letter C entry. WLASL publishes a computational-use agreement and requires a request for preprocessed or missing videos. The official ASL Citizen full archive is 42.8 GB, exceeding the roughly 23 GiB available during the run, and its research license restricts sharing. I added no external videos. A follow-up dataset could use consented recordings for all 14 classes or a vetted combination of licensed datasets. [WLASL source and terms](https://github.com/dxli94/WLASL), [WLASL v0.3 metadata](https://github.com/dxli94/WLASL/blob/master/start_kit/WLASL_v0.3.json), [ASL Citizen download](https://www.microsoft.com/en-us/download/details.aspx?id=105253), [ASL Citizen research license](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/).

## Methodology and training

Each example contains 30 uniformly sampled or repeated frames. Each frame includes 33 pose, 21 left-hand, and 21 right-hand xyz landmarks, with zeros for missing positions. The shared normalizer centers the landmarks at the shoulder midpoint and scales by shoulder width. The 33,486-parameter Keras model masks fully missing frames, feeds the sequence into a 32-unit LSTM with L2 kernel regularization, applies 0.20 dropout, and outputs 14 softmax scores. Integer labels are trained with sparse categorical cross-entropy and Adam at 0.001 with gradient clipping. The balanced training set uses equal class weights.

I used seed 4201, batch size 7, and a fixed budget of 70 epochs. Eight deterministic variants per training sequence yielded 112 augmented examples plus 14 originals. The augmentations use small temporal shifts and resampling, mild rotation and scaling, and coordinate noise while preserving missing landmarks. They were generated after splitting. The fixed final epoch was specified before test scoring because there was no separate valid validation split. The evaluation code checks the model and recording manifest hashes against training metadata. On the Apple M2 CPU, the recorded run took 6.14 seconds. Final training accuracy was 100% and training loss was 0.0205.

The baseline uses the mean feature vector across each sequence and predicts the nearest class centroid, using Euclidean distance. Its centroids use only original training examples. The LSTM and baseline were evaluated on the same 13 clips.

## Evaluation and error analysis

| Metric | LSTM | Nearest centroid |
|---|---:|---:|
| Correct / test recordings | 5 / 13 | 5 / 13 |
| Accuracy | 0.3846 | 0.3846 |
| Macro precision | 0.2857 | 0.2381 |
| Macro recall | 0.3571 | 0.3571 |
| Macro F1 | 0.3095 | 0.2738 |
| Macro F1 across classes with test support | 0.3333 | 0.2949 |

Primary macro averages include all 14 configured classes. Undefined metrics, including H's zero-support recall, are recorded as zero. The LSTM recognized B, C, HELLO, SORRY, and THANKYOU. It classified F, I, and NO as YES, the most common predicted destination for errors. It also misclassified D as B with 0.944 confidence and I as YES with 0.830. Several errors therefore remained even when hands were visible in all 30 frames. At the webcam's 0.65 threshold, 7 of 13 test clips passed and 4 of those 7 were correct. This threshold is an uncalibrated demo default.

The large gap between the augmented training accuracy and the held-out recording accuracy suggests overfitting to the small training set. Differences between recording conditions and hand-pose trajectories may also contribute. One test clip per tested class prevents stable estimates or reliable conclusions about the relative performance of the two models.

The [confusion matrix](../results/confusion_matrix.png) shows all configured labels. The [accuracy](../results/training_accuracy.png) and [loss](../results/training_loss.png) curves show the fixed training run and indicate why a validation curve is unavailable. See also the [per-class plot](../results/per_class.png), [class distribution](../results/class_distribution.png), [complete metrics](../results/metrics.json), and [misclassified recordings](../results/misclassifications.csv).

## Integration and verification

Webcam inference shares the same feature ordering and normalization. I moved preview mirroring after landmark extraction to keep model input orientation consistent with video decoding. The live recognizer accumulates 30 frames, confirms consecutive predictions, discards uncertain predictions, and rearms duplicate recognition after a hands-down pause. The capture loop closes the device and window on exit. There is still a temporal difference between an entire clip resampled to 30 frames and a live window of 30 camera frames.

A fresh MediaPipe pass on held-out `HELLO_clip2.avi` predicted HELLO with 0.9783 confidence, matching stored-landmark inference to within floating-point precision. Replaying those landmarks into the live buffer with repeated end frames produced one accepted HELLO token and passed that sequence to the raw text output. The Mac's physical camera remains untested. Automated software tests use deterministic synthetic fixtures, separate from the real-data evaluation. All 8 inherited and 12 new tests passed.

The optional text refiner accepts an ordered list of gloss strings and returns a separate English string. The integration preserves the original sequence, and the fallback displays raw glosses. The integration was tested with a synthetic callable. Evaluation of Colton's actual NLP component and meaning preservation remains pending.

## Limitations and next steps

Collect at least three independent recordings per class to create train, validation, and test partitions, and increase the number of signers substantially before making performance claims. Record pseudonymous signer, session, and background IDs with consent, verify duplicate hashes and taxonomy, and assign all variants of one recording to the same split before augmentation. Use separate held-out signers and settings to test generalization. Choose checkpoints and confidence thresholds using independent validation recordings. Keep model inputs and any personal recordings local when practical. Test the webcam and the real text refiner together, and ask qualified ASL users to review meaning preservation and accessibility.

The project demonstrates a complete train–save–evaluate loop and an integrated isolated-sign prototype. The observed test sample is too small to support claims about recognition of unseen signers and backgrounds or practical ASL interpretation.
