# REED-EEG: Reliability-aware Evaluation of Explanation Drift in Continual EEG Learning

## Abstract

How much does a decoder change its use of EEG signals when its accuracy on an earlier task improves? We study this question by measuring how spectral occlusion changes the true-class margin across channels and frequency bands. We screen reliance maps for split-half reliability and held-out faithfulness, then estimate post-hoc explanation drift (PED) by adjusting cross-checkpoint divergence for within-checkpoint split variability. We compare sequential fine-tuning, elastic weight consolidation (EWC) and Dark Experience Replay++ (DER++) across 27 CBraMod runs. Following High-Gamma training, sequential fine-tuning improved BCI IV-2a performance in all three seeds while shifting reliance substantially (mean relative forgetting −0.255, mean PED 0.243). EWC and DER++ each reduced PED in all 21 matched transitions relative to sequential fine-tuning. These observations support reporting changes in signal reliance alongside predictive retention.

## 1. Introduction

An EEG decoder can exploit several sources of evidence for the same prediction. If adaptation to a new task changes which signals support an old prediction, accuracy alone may leave that change invisible. The problem is particularly tangible for a shared EEG backbone that encounters motor imagery, executed movements and sleep staging in sequence. A frozen task head still receives features from an evolving encoder.

Work on continual EEG learning addresses adaptation across heterogeneous tasks [@zhou2026evobrain]. Research on drifting explanations and SHAP consistency has asked how attributions evolve in continual learners [@cossu2024clex; @cai2024shapc]. Studies of EEG foundation models also probe learned representations and predictions in spatial and spectral coordinates [@sirca2026beyond; @tang2026capture; @shama2026prism]. Connecting these questions requires a way to distinguish changes across training stages from variation in the explanations obtained at a single stage.

We ask how much old-task reliance changes immediately after a new task (RQ1), and how those changes relate to predictive forgetting and the choice of continual learning strategy (RQ2). We contribute a protocol for evaluating the repeatability and predictive relevance of channel–frequency maps, a subject-level measure of drift adjusted for split variability, and a matched comparison of three strategies under the same sequence of task updates.

## 2. Measuring changes in reliance

![Continual evaluation protocol](figures/project_architecture.png)

**Figure 1.** Each run uses one strategy throughout. We evaluate all seen tasks after each stage. Representative checkpoints determine which old tasks qualify for the explanation analysis.

For a previously learned task we compare the checkpoints immediately before and after a new stage. Performance is the average across test participants of their mean recall across observed classes. We divide the before-minus-after difference by the initial margin above chance (Eq. 1). Negative values indicate improvement. We retain only the raw difference if the initial margin above chance falls below 0.05.

For explanations we reuse fixed validation examples split within participant and class. We concatenate one-second patches and zero the real Fourier coefficients of one channel in one frequency band before inverse transformation. We measure the drop in the true-class logit relative to the strongest alternative, retaining misclassified trials. We average drops within class and then across classes for each participant and split (Eqs. 2–3). Positive entries identify perturbations that reduce the true-class margin.

We first require reproducible signed maps. All participant split-half cosines must be finite, their median must reach 0.70, and at least two thirds must reach 0.50. We then select the highest-ranked cells on the fit split and mask them jointly on the held-out split. Both the margin drop and the balanced accuracy drop must exceed their respective 95th percentiles under size-matched controls (Eq. 4, Appendix C).

For each eligible participant we normalize the positive part of each map to unit mass. Let B and A denote before and after, f and g denote the two splits, and J denote base-2 Jensen–Shannon divergence. Suppressing the participant index, we compute

$$
\begin{aligned}
PED_s={}&\tfrac12[J(P_{Bf},P_{Ag})+J(P_{Bg},P_{Af})]\\
&-\tfrac12[J(P_{Bf},P_{Bg})+J(P_{Af},P_{Ag})].
\end{aligned}
$$

The second term estimates how much the maps vary across examples at each checkpoint. We retain negative estimates and average over participants only after subtraction (Eqs. 5–7). Normalization makes the comparison sensitive to redistribution while discarding overall positive magnitude and negative effects.

## 3. Experimental protocol

We used BCI IV-2a motor imagery [@brunner2008graz], High-Gamma motor execution and rest [@schirrmeister2017] and Sleep-EDF Sleep Cassette staging [@sleepedf]. Participant counts for training, validation and testing were 5/2/2, 7/4/3 and 48/15/15, respectively. We used 22 common channels for the motor datasets and two bipolar derivations for sleep. Signals were restricted to 0.5–40 Hz and sampled at 200 Hz. Appendix A describes windows and splits.

We adapted the final four encoder blocks of CBraMod [@wang2025cbramod] and the current task head for 2,500 AdamW updates per stage. Task identity selected the head at evaluation. We compared sequential fine-tuning with offline EWC [@kirkpatrick2017ewc] at $\lambda=10^5$ and DER++ [@buzzega2020der] with an 8 MiB replay reservoir. The methods shared the current-task update budget, with additional Fisher estimation or replay as applicable.

Each method ran three task orders with seeds 3407, 42 and 2026 (Appendix B). We matched each transition by order, seed and direction. To compare methods we averaged paired PED differences within each order–seed block and then weighted the nine blocks equally (Eq. 8). We resampled blocks 20,000 times for percentile intervals. Correlations describe transition cells that share participants and training histories.

## 4. Results

### 4.1. Which maps qualify?

| Dataset | Median cosine | Subjects ≥ 0.50 | Margin drop (control P95) | BA drop, pp (control P95) | PED analysis |
|---|---:|---:|---:|---:|---|
| BCI IV-2a | 0.863 | 2/2 | 1.904 (0.725) | 25.06 (12.11) | Included |
| High-Gamma | 0.992 | 4/4 | 1.801 (1.594) | 25.63 (25.53) | Included |
| Sleep-EDF | 0.997 | 15/15 | 1.481 (2.036) | 29.99 (36.51) | Excluded |

**Table I.** Reliability and held-out faithfulness at representative seed-42 checkpoints. Parentheses give control 95th percentiles. BA drops are in percentage points.

Sleep had the highest median cosine, yet neither drop exceeded its control threshold. A repeatable map can therefore fail to identify especially influential cells. We kept sleep in training and performance evaluation and excluded it as an old-task PED target. High-Gamma cleared the BA criterion by only about 0.10 percentage points. The resulting analysis included 63 transitions across the three methods.

### 4.2. Improved performance with shifting reliance

![BCI reliance before and after High-Gamma](figures/figure2_reliance_shift.png)

**Figure 2.** Positive reliance mass on BCI IV-2a under sequential fine-tuning, averaged over three forward-order seeds. The difference panel gives percentage-point changes. We computed PED separately for each participant.

BCI IV-2a performance improved after High-Gamma in all three sequential runs. Mean relative forgetting was −0.255 ± 0.100 while PED reached 0.243 ± 0.067, the highest directional mean for this strategy. The delta-band share at CPz fell from 9.01% to 0.54%. The beta-band share increased by 5.78 percentage points at the same channel and by 5.83 at P1. These shifts describe the relative allocation of positive reliance.

| Old task ← Newly learned task | n | Sequential FT: F_rel | Sequential FT: PED | EWC: F_rel | EWC: PED | DER++: F_rel | DER++: PED |
|---|---:|---:|---:|---:|---:|---:|---:|
| BCI ← High-Gamma | 3 | -0.255 ± 0.100 | 0.243 ± 0.067 | -0.113 ± 0.062 | 0.015 ± 0.004 | -0.070 ± 0.101 | 0.052 ± 0.012 |
| BCI ← Sleep | 6 | 0.067 ± 0.171 | 0.140 ± 0.024 | 0.064 ± 0.093 | 0.017 ± 0.005 | -0.053 ± 0.108 | 0.069 ± 0.018 |
| High-Gamma ← BCI | 6 | 0.156 ± 0.036 | 0.082 ± 0.020 | -0.009 ± 0.006 | 0.0003 ± 0.0002 | 0.036 ± 0.051 | 0.033 ± 0.006 |
| High-Gamma ← Sleep | 6 | 0.153 ± 0.049 | 0.169 ± 0.042 | 0.004 ± 0.021 | 0.010 ± 0.004 | 0.003 ± 0.021 | 0.063 ± 0.016 |

**Table II.** Immediate changes on the old task after the indicated new task. Each entry is the mean ± sample standard deviation over n order–seed cells per strategy. Histories can differ within a direction.

### 4.3. Matched differences across strategies

![Transition associations and paired differences](figures/figure3_performance_ped.png)

**Figure 3.** (a) Relative forgetting and PED for 21 transitions per method. (b) Method-minus-sequential PED under matched conditions. Boxes span the interquartile range, horizontal lines mark medians and diamonds mark cell means.

Within-method Spearman correlations were −0.370 for sequential fine-tuning, 0.088 for EWC and −0.214 for DER++. EWC and DER++ each yielded lower PED than sequential fine-tuning in all 21 comparisons. All nine block differences were negative for each contrast (two-sided exact sign test, unadjusted p = 0.00390625 each). Mean block differences were −0.1222 for EWC (95% bootstrap interval [−0.1481, −0.0955]) and −0.0804 for DER++ [−0.1032, −0.0581].

## 5. Discussion and conclusion

The BCI result illustrates why choosing a strategy depends on the evaluation target. Sequential fine-tuning produced the largest mean performance gain in this direction and also the largest shift in reliance. EWC yielded the smallest mean PED in all four directions. Whether stability is desirable depends on which evidence was useful to retain. Adaptation could also replace a spurious cue.

Spectral occlusion can produce atypical inputs, and scalp channels mix sources. The maps quantify model responses to this intervention. They cannot localize a neural mechanism. Screening at representative checkpoints leaves open how faithfulness evolves later. Only two BCI and four High-Gamma validation participants contributed to PED, and test performance came from different individuals. The intervals characterize variation across the observed training blocks with shared data. Population generalization and participant-level associations remain open.

For this backbone and these orders, predictive gains coexisted with redistribution of channel–frequency reliance. Reporting both measures makes this trade-off visible. Future evaluations could repeat the gates at each stage and test whether preserving reliance improves robustness under new recording conditions.

## References

Citation keys resolve in [references.bib](references.bib). Equation numbers follow the accompanying [equation sheet](02_EQUATIONS.md).
