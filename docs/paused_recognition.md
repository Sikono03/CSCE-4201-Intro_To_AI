# Pause-first recognition reliability

The Qt interface and the existing OpenCV presets remain available. The pause-first backend collects a complete gesture, preserves short detector gaps, and waits for a neutral interval before ordering one accepted token. Repeating a sign requires a new neutral interval. **Manual confirmation** lets the signer review a candidate before it enters the raw draft. Colton's callable interface and the local English fallback remain available.

## Root-cause audit

The audit used 85 known-sign and 22 unknown-sign ASL Citizen development clips. The new landmark cache runs original video frames through the same input resize, MediaPipe graph, and shoulder normalization used by Qt. Selective offline extraction in the earlier 17-word experiment followed a different frame sampling schedule.

| Development check | Correct |
|---|---:|
| Frozen 17-word model on original prepared validation landmarks | 63/67 |
| Frozen 17-word model on complete webcam-equivalent clips | 65/67 |
| Frozen five-word model on complete webcam-equivalent clips | 18/18 |
| Original desktop router given complete clips with explicit boundaries | 10/85 |
| Original desktop decoder and router together | 18/85 |
| Pause-first word router with signer-grouped out-of-fold scoring | 69/85 |

The old route rejected 75 of 85 known complete signs. Segmentation had limited room to fix that rejection on its own. Decoder settings trained on connected Épée keypoints had transferred poorly to standalone webcam-style clips. The specialist models remained strong when each received the full isolated sign and its own label domain. This separates the application integration problem from the isolated-model accuracy.

The new decoder buffers the visible sign and includes four frames of observed context. On development, a nine-frame neutral interval and ten visible frames per segment worked best. It bridges shorter gaps and scores the completed gesture. A 26-frame trailing ablation got 62/85. A depth-removed whole-sign ablation got 66/85. Whole shoulder-normalized xyz gave 69/85, and the proposed hip-rest heuristic did not improve that setting.

The validation grid compared window representations, pause lengths, context, calibration features and rejection thresholds. A regularized reliability model used signer-grouped cross-validation on the two word heads' proposed labels. The selected whole-sign calibration used confidence and margin. Its view-agreement input was constant because the winning configuration uses one view. Adding explicit motion and hand-presence features to the lexical gate increased unknown rejection in development and rejected too many correct known words for the chosen objective. The legacy A–I expert stays behind a one-hand stillness gate and the word route. Static handshape ambiguity remains unresolved.

The original five- and 17-word specialists were selected for the first pause-first profile. A separately trained 22-word challenger reached 90.59% on the existing word-validation split at epoch 28, then accepted 62/85 full-rate development clips correctly in the paused routing experiment. The selected specialists accepted 69/85 and produced 27/46 exact assembled development sequences versus 21/46 for the challenger. The specialists rejected 7/22 unknown development recordings. These validation scores compare operating points and are not test results.

## Independent PopSign evaluation

The test used 78 previously untouched [PopSign ASL v1.0 recordings](https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/) from six source signers. It contained 66 recordings across 11 overlapping word signs and 12 examples of two unsupported signs. The publisher's isolated **game/test** archives were retrieved selectively by byte range. The profile was frozen before recognition was run on those clips. Video hashes were checked against the local ASL Citizen recordings. A cross-corpus person identity match could not be verified.

| Metric on the same recordings | Original desktop | Pause-first |
|---|---:|---:|
| Correct supported isolated recordings | 8/66 (12.12%) | 18/66 (27.27%) |
| Supported isolated recordings with any output | 22/66 | 49/66 |
| Unsupported recordings rejected | 9/12 | 3/12 |
| Exact assembled paused sequences | 0/36 | 0/36 |
| Word error rate on the 102 reference tokens | 90.20% | 70.59% |
| Deletions / substitutions / insertions | 64 / 28 / 0 | 24 / 48 / 0 |

Closing the whole sign reduced missed tokens, but it accepted more unknowns and made more substitutions. The dataset shift remained large. No phrase matched exactly on this cohort. The 36 sequences are assembled same-signer clips with inserted neutral frames. They are not natural continuous video recordings. The completed-boundary model call took 94.4 ms median and 120.0 ms p95 on the M2 after landmark extraction. A nine-frame neutral interval also adds capture time. [Per-class counts, attempts, and full development grid](../results/paused/benchmark.json).

## Verified desktop rehearsals

| Local replay | Backend | Accepted glosses | English or spelling |
|---|---|---|---|
| YOU HUNGRY validation replay | Both | YOU HUNGRY | You are hungry. |
| PLEASE HELP ME validation replay | Both | PLEASE HELP | Please help. |
| ME NEED HELP validation replay | Both | YES NEED HELP | English withheld |
| ME WANT1 WATER validation replay | Pause-first specialists | YES WANT1 WATER | English withheld |
| ME LOVE YOU validation replay | Pause-first specialists | YES YOU | English withheld |
| C course diagnostic | Pause-first specialists | HELLO | Hello. |

These are replays through actual desktop capture and recognition. The selected adapted profile also opened and released the built-in 1920 × 1080 camera on the M2. “You are hungry.” came from vocabulary validation footage. “Please help.” omitted the last reference gloss. Both profiles confused ME with YES. The course C replay exposes a routing regression for the specialist fallback relative to the original desktop. The adapted profile has no independent alphabet evaluation. The standalone `python webcam.py --preset alphabet` is preserved for the A–I letters.

Start with `python app.py`, then **Start camera**. Leave the hands out of frame for about half a second between signs and confirm that each token has appeared before continuing. Use **Manual confirmation** to review uncertain signs or **Undo** to correct the draft. To replay the verified example without saving new footage, run `python app.py --video data/research/rehearsal_you_hungry.mp4` in the original research checkout, then click **Finalize**.

The word vocabulary remains HELLO, NO, SORRY, THANKYOU, YES, GO, HELP, HOME, HUNGRY, LIKE, LOVE, ME, NEED, NOT, NOTUNDERSTAND, PLEASE, SCHOOL, THIRSTY, UNDERSTAND, WANT1, WATER and YOU. The application still includes the exploratory A–I expert. There was no suitable fresh signer-tagged alphabet cohort in this run. The earlier report describes the static alphabet source and the missing data for reliable dynamic fingerspelling. Natural continuous recognition was not reevaluated in this pause-first experiment. [Earlier alphabet investigation](unified_recognition.md#alphabet-and-vocabulary-evidence-gap) · [Record an independent cohort](recording_plan.md).

## Reproduce the pause-first experiment

Use the [original desktop setup and model artifacts](unified_recognition.md#reproduce-the-model-and-router) first. Teammates can regenerate everything under the ignored research directory without modifying the earlier datasets, models, or reports.

```bash
python paused_data.py development
python unified_train.py --words-only
python paused_benchmark.py freeze
python popsign_holdout.py --prefixed-only
python paused_data.py popsign
python paused_benchmark.py evaluate --out data/research/paused_reproduced.json
QT_QPA_PLATFORM=offscreen python -m pytest -q test.py tests
```

The Apple desktop graphics service must be available to MediaPipe. You can pass `--workers 1` on a memory-constrained machine. Qt loads the validated adapted profile when available, then tries the frozen pause-first specialist profile, then the original Qt profile. The PopSign archive is CC BY 4.0. ASL Citizen has separate research terms. [PopSign acquisition guide](https://signdata.cc.gatech.edu/view/guides/downloading_popsign/index.html) · [ASL Citizen terms](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/).

## Domain adaptation protocol

The second experiment reserved 70 PopSign clips from eight actors for training, 65 clips from five actors for validation, and 54 clips from four other actors for the new test. All three groups are disjoint from the six people in the first PopSign test. The test partition came from an unused subset of the publisher's larger `game/train` archive because the remaining publisher test prefix could not supply enough new actors. The experiment normalizes the publisher's two signer-ID prefixes into a single key and checks source video hashes. The initial six actors never entered the adaptation fit.

The challenger adds a reject output covering unsupported training signs. It mixes the frozen specialists' original training examples with PopSign training clips without altering those checkpoints. Validation compares xyz and depth-removed xy candidates, then checks the acceptance threshold against each capture domain. Deployment requires a validation improvement, at most four fewer correct native development clips, and no reduction in PopSign rejection on validation. Final test results cannot choose the application profile.

The adaptation training tracks are full rate. The new adaptation validation and test used landmarks from frames sampled at up to 10 Hz to fit the M2 compute budget. Between selected frames, the processor holds the last observed landmark vector on the existing frame timeline. This retains the original pause duration and introduces no new recordings. Both comparison systems receive those same tracks.

After reproducing the first pause-first profile, acquire the additional splits and freeze the adapted model before evaluating it.

```bash
python popsign_holdout.py --split train --signers 8 --compact --prefixed-only \
  --out data/research/paused_adapt_train
python popsign_holdout.py --split val --signers 5 \
  --exclude data/research/paused_popsign/manifest.json \
  --exclude data/research/paused_adapt_train/manifest.json \
  --out data/research/paused_adapt_val
python popsign_holdout.py --split train --signers 4 --compact --unseen-negatives \
  --exclude data/research/paused_popsign/manifest.json \
  --exclude data/research/paused_adapt_train/manifest.json \
  --out data/research/paused_adapt_test
python paused_data.py popsign --corpus data/research/paused_adapt_train \
  --out data/research/paused_adapt_train.npz
python paused_data.py popsign --corpus data/research/paused_adapt_val \
  --out data/research/paused_adapt_val.npz --tracking-fps 10
python paused_adaptation.py train
python paused_data.py popsign --corpus data/research/paused_adapt_test \
  --out data/research/paused_adapt_test.npz --tracking-fps 10
python paused_adaptation.py evaluate --out data/research/paused_adaptation_reproduced.json
```

The checks reject any shared PopSign signer or video hash among the four groups before scoring. The first test corpus contributes exclusion keys only during adaptation training.

The selected local checkpoint is `data/research/paused_adaptation/xyz.keras`. Its ordered labels are in `xyz.labels.json`, with acceptance settings and artifact hashes in `profile.json` in the same directory. Keep the three files together for a permitted local installation. Git tracks the training code and metric reports. The ignored research directory holds the checkpoints and source data. Teammates with dataset access can use the commands above to build their own checkpoint.

## Domain adaptation results

Both candidates had 23,823 parameters and used 319 known ASL Citizen training recordings, 12 ASL Citizen examples of unsupported words, and 63 PopSign training recordings with a usable detected segment. Eight PopSign signers contributed training recordings. The xyz checkpoint had the lowest validation loss at epoch 36 (0.8880). The xy checkpoint was selected within its run at epoch 28 (0.9594). The validation rule chose xyz, a confidence threshold of 0.50, and priority for a high-confidence static letter that passes the motion gate. It selected the adapted model for Qt before the four-signer test ran.

| Validation check | Pause-first specialists | Domain-adapted |
|---|---:|---:|
| ASL Citizen known isolated recordings correct | 69/85 | 66/85 |
| ASL Citizen assembled sequences exact | 27/46 | 14/46 |
| ASL Citizen assembled sequence word error rate | 20.80% | 32.00% |
| PopSign known isolated recordings correct | 18/55 | 35/55 |
| PopSign unsupported recordings rejected | 3/10 | 8/10 |
| PopSign assembled sequences exact | 3/30 | 8/30 |
| PopSign assembled sequence word error rate | 65.88% | 32.94% |

The four untouched signers contributed 54 recordings. The 41 known recordings covered 11 overlapping words. These scores compare both systems on the same frozen landmark tracks and 21 assembled same-signer sequences with neutral frames.

| Held-out check | Pause-first specialists | Domain-adapted |
|---|---:|---:|
| Known isolated recordings correct | 9/41 (21.95%) | 24/41 (58.54%) |
| Known isolated recordings with any output | 29/41 | 37/41 |
| Unsupported recordings rejected | 4/13 | 7/13 |
| Exact assembled paused sequences | 0/21 | 8/21 |
| Word error rate on 61 reference tokens | 80.33% | 34.43% |
| Deletions / substitutions / insertions | 14 / 32 / 3 | 3 / 13 / 5 |

The adapted model exactly recovered HELLO PLEASE THANKYOU, PLEASE WATER THANKYOU, HELLO YES THANKYOU, and HELLO NO THANKYOU on at least one held-out assembled replay each. HELLO was correct on 4/4 isolated test recordings. GO, HUNGRY and THIRSTY were each correct on one recording. Rejection improved for APPLE and BIRD, whose labels contributed training examples from different signers. It rejected only 1/6 examples of CAT and DOG, the two unsupported signs absent from training. The higher insertion count shows that acceptance and segmentation can still produce extra tokens. Results cover a small, paused word cohort with sampled landmarks. Cross-domain ASL Citizen validation sequences regressed, and natural continuous signing and full alphabet reliability remain unverified. [Per-class results, recipe attempts, and frozen selection](../results/paused/adaptation.json).
