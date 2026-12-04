# Signer-disjoint follow-up experiment

## Scope and data sources

The original 14-class checkpoint and its 5/13 held-out result remain available. The follow-up benchmark contains five of the existing signs with reliable public signer metadata. It answers a different question from the original experiment. Results from the two test sets should be reported separately.

| Dataset | What was verified | Use in this experiment |
|---|---|---|
| ASL Citizen v1.0 | Official metadata contains HELLO, NO, SORRY, THANKYOU, and YES in every split. Exact A–I glosses are absent. Microsoft makes the data available for noncommercial research, with redistribution restrictions. | Acquired 153 recordings through bounded HTTP range requests against the official ZIP, about 81 MiB of local videos. Preserved its signer-disjoint train, validation, and test partitions. |
| WLASL v0.3 | The official catalog contains exact glosses for 13 of 14 labels. Letter C is absent. Entries include signer IDs, source URLs, and frame boundaries. The project provides a computational-use agreement and a request process for preprocessed missing videos. | Catalog and terms reviewed. Its incomplete vocabulary and fragmented upstream sources leave a gap for an independent full-vocabulary benchmark. |
| SignAlphaSet v3 | The CC BY 4.0 dynamic archive has all 14 labels. The downloaded archive matched the publisher's SHA-256, and all 28 same-named course clips were byte-identical. Of 130 target-class members, 100 distinct files were additional to the course archive. The published ZIP contains no signer manifest. | The extra files were kept out of the benchmark because signer and source-recording independence cannot be established. See the [overlap audit](../results/signalpha_overlap.json). |
| ASL-LEX and FSboard | ASL-LEX's CC BY 4.0 grant excludes reference videos. FSboard is continuous fingerspelling with phrase-level prompts. | Neither supplies the required independent isolated A–I video labels directly. |

Sources: [ASL Citizen catalog and split description](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-description/), [official archive](https://www.microsoft.com/en-us/download/details.aspx?id=105253), [ASL Citizen research terms](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/), [WLASL v0.3](https://github.com/dxli94/WLASL), [SignAlphaSet v3 (Garg et al.)](https://doi.org/10.17632/8fmvr9m98w.3), [ASL-LEX terms](https://asl-lex.org/download.html), [FSboard](https://openaccess.thecvf.com/content/CVPR2025/papers/Georg_FSboard_Over_3_Million_Characters_of_ASL_Fingerspelling_Collected_via_CVPR_2025_paper.pdf).

## Experimental design

Each clip is decoded with a fresh MediaPipe Holistic tracker and normalized by shoulder midpoint and width using the original extractor. The input remains 30 frames of 225 xyz landmark coordinates. The extraction audit checks that paths, file hashes, landmark hashes, participant IDs, and original recording IDs if provided do not cross partition boundaries. The five-sign model learned from ASL Citizen only. Neither the old course test set nor the newly held-out ASL Citizen set was used for model selection.

The compact LSTM and bidirectional LSTM use a framewise projection, recurrent pooling, dropout, sparse cross-entropy, and Adam with gradient clipping. The hand-motion variants derive palm-scale wrist-relative handshape, shoulder-relative wrist position, wrist velocity, explicit presence, and selected body points. Velocity is zeroed when either adjacent frame lacks that hand. Augmentation uses small temporal shifts and resampling, rotations, scale changes, and coordinate noise applied only to training landmarks. The no-augmentation BiLSTM serves as an ablation.

Each candidate uses the minimum-validation-loss checkpoint with patience-based early stopping and learning-rate reduction. The winner is chosen by validation macro F1, then validation accuracy and loss. A separate evaluation command checks the frozen checkpoint hash and opens test data after selection. It also scores a nearest-centroid baseline trained on the same originals and the frozen original 14-class checkpoint restricted to the five benchmark classes for a same-test comparison. Subject-level bootstrap intervals resample whole test signers.

The recordings, participant identifiers, processed landmarks, and model weights are research-local artifacts. The committed results contain only aggregates. Delete the local ASL Citizen participant data and its copies when the research use ends, consistent with the publisher's terms.

## Dataset and validation results

All 153 recordings yielded usable landmarks. The partitions contain 76 clips from 25 signers for training, 18 clips from 4 signers for validation, and 59 clips from 11 signers for testing. There was no overlap by signer ID, source file, exact video bytes, or exact feature array. No sample was dropped. Signer IDs alone do not establish background independence.

| Candidate | Units | Dropout | Augmented variants per training clip | Best epoch | Validation accuracy | Validation macro F1 | Validation loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shoulder-normalized LSTM | 32 | 0.25 | 0 | 52 | 72.22% | 0.6648 | 0.5630 |
| Hand-motion LSTM | 40 | 0.30 | 3 | 14 | 100% | 1.0000 | 0.0716 |
| Hand-motion BiLSTM | 32 per direction | 0.35 | 3 | 65 | 100% | 1.0000 | 0.0145 |
| Hand-motion BiLSTM | 32 per direction | 0.35 | 0 | 75 | 100% | 1.0000 | 0.0282 |

The augmented BiLSTM won the validation tie on loss. It has 29,701 parameters and fit in about 31 seconds on the Apple M2 CPU with TensorFlow 2.19.1, Keras 3.11.3, batch size 8, and seed 4201. The unaugmented BiLSTM tied it on validation macro F1, so the result does not establish an accuracy benefit from augmentation alone. Feature engineering, architecture, and regularization also changed between some candidates. With only four validation signers, the ranking should be rechecked on a larger development cohort.

## Frozen held-out test

| Model on the same 59 recordings | Correct | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Validation-selected BiLSTM | 56 | **94.92%** | **0.9423** |
| Nearest centroid | 22 | 37.29% | 0.3778 |
| Original 14-class model restricted to the five benchmark labels | 9 | 15.25% | 0.0848 |

The unrestricted original model got 6/59 correct. Its different training source and label scope mean the gap cannot be attributed to architecture alone. The BiLSTM's approximate 95% signer-bootstrap accuracy interval was **90.0%–98.4%**. This interval describes variation among the sampled test signers and does not establish performance on other data sources or all 14 signs.

All three BiLSTM errors were between NO and YES. One NO became YES, and two YES clips became NO. HELLO, SORRY, and THANKYOU were all correct in this sample. The three misclassified clips averaged more hand-visible frames than the correct clips, so this small error set does not support attributing the errors to missing hands. At the existing webcam threshold of 0.65, 57 clips were accepted and 56 of those were correct. The threshold was applied as a fixed demo setting.

Figures and data are in [results/citizen/](../results/citizen), including the [confusion comparison](../results/citizen/confusion_comparison.png), [training accuracy](../results/citizen/training_accuracy.png), [training loss](../results/citizen/training_loss.png), and [per-class metrics](../results/citizen/metrics.json).

## Webcam and next steps

The [expanded report](expanded_recognition.md) documents a separate 17-class experiment and the new webcam modes. The five-class scores on this page apply to the frozen five-sign model.

The improved webcam preset validates the selected checkpoint and ordered label map, then uses the same MediaPipe normalization as offline extraction. The selected model accepted HELLO when a 54-frame validation clip was played through the webcam loop. The original preset accepted HELLO on a course clip. The development process could not read a physical camera frame, so use the [macOS camera check](demo_guide.md#run-the-live-demo) for the on-device rehearsal. The raw-gloss and optional refiner output contract was tested with a callable that received the accepted HELLO gloss and returned English. Colton's actual refiner still requires an end-to-end project test.

The [reproduction guide](demo_guide.md#reproduce-the-five-class-checkpoint) gives teammates a way to build and verify the local checkpoint. A rerun from the prepared landmarks on the same M2 selected the same epoch and produced byte-identical aggregate metrics and training history. The [contribution figures](demo_guide.md#slides-for-bahars-contribution) use the frozen reports.

The [14-class feasibility check and recording plan](recording_plan.md) document the remaining coverage gap. The next evaluation should collect independent A–I clips, test new backgrounds, and gather more examples of YES and NO. Freeze that final test cohort before using any new results to adapt the model.
