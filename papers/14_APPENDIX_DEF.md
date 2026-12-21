# Supplementary results and scope

## Appendix D. From participants to a table entry

For sequential fine-tuning, forward order, seed 3407 and BCI ← High-Gamma, the [subject records](evidence/review_evidence.json) give the following calculation.

| Participant | Cross | Within | PED |
|---|---:|---:|---:|
| A06 | 0.505428 | 0.135216 | 0.370212 |
| A07 | 0.382171 | 0.114625 | 0.267546 |

Averaging the unrounded differences gives 0.318879. The corresponding test-set relative forgetting is −0.149452. The other seeds contribute (−0.348969, 0.216539) and (−0.265879, 0.193792) for (relative forgetting, PED). The three observations yield the first sequential entry of Table II. The [full transition table](figures/figure3_performance_ped.csv) retains unrounded values.

## Appendix E. Matched block analysis

Each row averages within the same order and seed after subtracting sequential PED for each direction.

| Order | Seed | Directions | EWC − FT | DER++ − FT |
|---|---:|---:|---:|---:|
| forward | 3407 | 3 | -0.181831 | -0.139291 |
| forward | 42 | 3 | -0.161406 | -0.117861 |
| forward | 2026 | 3 | -0.147481 | -0.095982 |
| reverse | 3407 | 1 | -0.071915 | -0.044273 |
| reverse | 42 | 1 | -0.058350 | -0.027423 |
| reverse | 2026 | 1 | -0.082462 | -0.045636 |
| challenging | 3407 | 3 | -0.121078 | -0.088778 |
| challenging | 42 | 3 | -0.125937 | -0.070850 |
| challenging | 2026 | 3 | -0.149611 | -0.093472 |

The cell means are −0.1369 and −0.0922. Equal weighting of the nine rows gives −0.1222 and −0.0804. We drew nine rows with replacement per replicate using NumPy default_rng with seed 20260818, preserving first occurrence in the evidence export. The 2.5th and 97.5th percentiles of 20,000 replicate means give the intervals in Section 4.3. Under independent equiprobable signs, nine of nine negative differences give a two-sided probability of 2/512. Both contrasts share the baseline. Reusing participants and orders limits inference beyond these runs.

## Appendix F. Protocol history and exclusions

- The initial task set included PhysioNet-MI. Its participant-level attribution test yielded median cosine 0.3578 with only 3/18 reaching 0.50. The replacement analysis used High-Gamma. This selection conditions the conclusions on passing a measurement screen.
- For the sequential stability check, a Sleep ← BCI replicate had headroom 0.0482. The amendment used raw forgetting for that entire direction in the stability check. The 0.05 threshold for relative forgetting remained unchanged. All reported PED cells have valid relative values.
- Earlier Fisher overlap and intervention studies did not establish a mechanism for these shifts. The empirical Fisher used by EWC is a training component.
- The original offline joint-reference gate failed for two of three High-Gamma joint seeds. Later exploratory seeds 7, 123 and 999 are outside the main matrix. No conclusion about alignment to an offline optimum follows from lower PED.
