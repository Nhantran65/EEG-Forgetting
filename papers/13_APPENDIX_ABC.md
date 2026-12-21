# Supplementary methods

## Appendix A. Data and preprocessing

| Dataset | Source rate | Task labels | Participant assignment (train / validation / test) | Model input |
|---|---:|---|---|---|
| BCI Competition IV-2a | 250 Hz | imagined left hand, right hand, feet, tongue | A01–05 / A06–07 / A08–09 | 22 × 4 × 200 |
| High-Gamma (NEMAR nm000172 v1.0.2, DOI 10.82901/nemar.nm000172) | 500 Hz | executed left hand, right hand, feet, rest | 1–7 / 8–11 / 12–14 | 22 × 4 × 200 |
| Sleep-EDF Expanded, Sleep Cassette | 100 Hz | W, N1, N2, N3, REM | 48 / 15 / 15, grouped by participant | 2 × 30 × 200 |

BCI trials covered [2,6) s from trial onset. We excluded EOG channels and expert-marked artifacts, recovered evaluation labels from the MAT files, and kept both sessions in the same participant split. For High-Gamma we used [0,4) s from event onset and grouped both source acquisitions by participant. Source acquisition names do not define the study split. Both motor datasets used common-average reference on the selected montage.

The sleep cohort included 153 recordings from 78 participants. We grouped nights by participant, mapped stages 3 and 4 to N3, removed movement and unknown labels, and retained up to 30 minutes of surrounding wakefulness at each end. Fpz–Cz and Pz–Oz retained their bipolar reference. Signals were band-limited to 0.5–40 Hz, resampled to 200 Hz and expressed in units of 100 microvolts. The final axes are channel, one-second patch and within-patch sample.

## Appendix B. Adaptation and experimental design

CBraMod used a pretrained patch embedding and 12 encoder blocks. The embedding and first eight blocks remained in evaluation mode. Each head flattened the channel by patch by 200 representation, then used hidden widths 800 and 200 with ELU and dropout before a K-logit output. We initialized all heads in canonical order before training. Only the current head and final four blocks were trainable.

We reset AdamW per stage, with batch size 64, learning rates 0.0001 for the backbone and 0.0005 for the head, cosine annealing to 0.000001, weight decay 0.05, gradient norm clipping at 1 and label smoothing 0.1. We used the completed stage checkpoint after 2,500 updates. A validation pilot on the original task set selected the smallest depth reaching 95% of the best mean chance-normalized score among 1, 2, 4 and 8 blocks. Four blocks scored 0.4335 against a threshold of 0.4249.

Sequential fine-tuning minimized current-task cross-entropy. Offline EWC added

$$
\frac{10^5}{2}\sum_{k<t}\sum_p F_{kp}(\theta_p-\theta^*_{kp})^2.
$$

Each completed nonfinal task retained its own anchor and diagonal empirical Fisher over the four trainable shared blocks. We averaged squared individual gradients of observed-label negative log likelihood over 1,024 training examples sampled without replacement in evaluation mode.

DER++ added $0.5\,\mathrm{MSE}(z_{replay},z_{stored})+0.5\,\mathrm{CE}(z'_{replay},y_{stored})$ from two independent replay draws of batch size 64 when available. Algorithm R sampled the stream of training draws, which may repeat trials and include the current task. The 8 MiB cap covered persistent storage with padded slots for signals, targets, logits and metadata (119 slots). Samples entered after the update with pre-update logits.

The original BCI-to-Sleep pilot compared EWC strengths 0, 1,000, 10,000 and 100,000 and replay budgets 0, 8, 16 and 32 MiB. Among candidates within 0.02 new-task BA of the corresponding baseline, selection minimized old-task relative forgetting with ties favoring the smaller setting. We retained these choices in the replacement matrix.

| Order | Sequence | Eligible old ← new per seed |
|---|---|---|
| Forward | BCI → HG → Sleep | BCI ← HG, BCI ← Sleep, HG ← Sleep |
| Reverse | Sleep → HG → BCI | HG ← BCI |
| Challenging | HG → BCI → Sleep | HG ← BCI, HG ← Sleep, BCI ← Sleep |

Each run yields one old-task comparison after stage two and two after stage three. Of 81 performance comparisons, 18 have sleep as the old task and are ineligible for PED. In forward order, BCI ← Sleep compares stages two and three, preserving the intervening HG history.

## Appendix C. Attribution validation

We assigned rows by SHA-256 rank within participant and class and reused row IDs at each checkpoint. Frequency intervals were [0.5,4), [4,8), [8,13), [13,30) and [30,40] Hz. The 22 motor channels in order were Fz, FC3, FC1, FCz, FC2, FC4, C5, C3, C1, Cz, C2, C4, C6, CP3, CP1, CPz, CP2, CP4, P1, Pz, P2 and POz.

| Dataset | Split seed | Fit / gate rows | Selected cells | Controls |
|---|---:|---:|---:|---|
| BCI | 20260815 | 489 / 493 | 22 of 110 | 200 random masks |
| HG | 20260818 | 1,966 / 1,968 | 22 of 110 | 100 unique random masks |
| Sleep | 20260821 | 6,777 / 6,782 | 3 of 10 | all 119 other triples |

The sleep amendment capped rows at 200 per participant and class before splitting. Different mask fractions and control sets limit cross-dataset comparisons. The BCI pilot originally averaged equally over subjects without class balancing. Reaggregating the saved scores with equal class weights gave cosines 0.926597 and 0.798806. All 22 selected cells were unchanged, allowing reuse of the saved faithfulness evaluation. This was an offline reaggregation.

For Figure 2 we averaged fit and gate group maps at each checkpoint, normalized their positive part, then averaged across seeds. Multiplication by 100 gives the displayed percentages. The signed difference sums to zero up to rounding because both maps have unit mass. A zero sum can therefore coexist with large PED.
