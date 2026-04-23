# Results Comparison Summary

This document summarizes the valid experiment records currently stored in `result_records`.

## Included Records

- `baseline_with_sss.json`: AutoRoute + SSS (`sss_alpha=0.5`)
- `nosss_autoroute.json`: original AutoRoute without SSS
- `fixed_autoroute_no_rope.json`: corrected auto-route run after mixed/uniform compatibility fix
- `thermal_autoroute.json`: thermal smoothing result for LibriSpeech at `r=0.6`
- `nosss_uniform.json`: fixed uniform weights, no SSS
- `fixed_soft_route_no_rope.json`: recalibrated soft_route full AudioMarathon run

## Removed Invalid Records

- `no_rope_soft_route_full.json`: removed because it was produced before the soft-route center calibration fix.
- `librispeech_uniform_vs_soft_route_uniform_mix.json`: removed because it depended on the same pre-fix soft-route behavior.

## Full AudioMarathon Comparison

Only valid full 10-task runs are compared below.

| Method | r=0.1 Macro Acc | r=0.1 WER | r=0.3 Macro Acc | r=0.3 WER | r=0.6 Macro Acc | r=0.6 WER |
|---|---:|---:|---:|---:|---:|---:|
| AutoRoute + SSS | 0.6382 | 2.65 | 0.6304 | 3.69 | 0.6227 | 21.85 |
| AutoRoute no SSS | 0.6374 | 2.40 | 0.6317 | 4.10 | 0.6257 | 10.33 |
| Fixed AutoRoute no RoPE (corrected) | 0.6358 | 2.40 | 0.6308 | 3.59 | 0.6247 | 10.31 |
| Uniform no SSS | 0.6362 | 2.70 | 0.6326 | 3.25 | 0.6255 | 10.70 |
| Fixed SoftRoute no RoPE | 0.6370 | 2.65 | 0.6323 | 3.17 | 0.6252 | 11.23 |

## Best by Ratio

### r=0.1

- Best macro accuracy: AutoRoute + SSS (`0.6382`)
- Best LibriSpeech WER: AutoRoute no SSS and Fixed AutoRoute no RoPE tie (`2.40`)
- Fixed SoftRoute is competitive on macro accuracy but not better on ASR.

### r=0.3

- Best macro accuracy: Uniform no SSS (`0.6326`)
- Best LibriSpeech WER: Fixed SoftRoute no RoPE (`3.17`)
- After leak-free calibration, soft_route becomes the strongest ASR result at moderate pruning.
- Corrected AutoRoute improves over original no-SSS auto on ASR (`3.59` vs `4.10`) but is still behind Fixed SoftRoute and Uniform.

### r=0.6

- Best macro accuracy: AutoRoute no SSS (`0.6257`)
- Best LibriSpeech WER: Fixed AutoRoute no RoPE (corrected) (`10.31`)
- Fixed SoftRoute no RoPE does not help at heavy pruning; WER rises to `11.23`.

## Fixed AutoRoute Observations

- The corrected fixed auto-route record includes a merge: `slue` reused from the earlier complete run, while the other 9 tasks come from the failed-only rerun.
- Aggregate routing now includes a non-zero `mixed` bucket, confirming the mixed/uniform compatibility issue is resolved.
- At `r=0.3`, corrected AutoRoute remains weaker than Fixed SoftRoute on ASR, but significantly improves over the earlier no-SSS auto result.

## Fixed SoftRoute Observations

- The recalibrated soft_route record now shows meaningful use of the `uniform` profile instead of collapsing entirely to `semantic-heavy`.
- Aggregate routing at `r=0.3` is: `semantic-heavy=3342`, `acoustic-heavy=1864`, `uniform=568`, `mixed=0`.
- HAD is now reported with `f1_macro` (not plain accuracy) in the fixed soft-route record.
- Similar caveat checked: `voxceleb_age` is still reported by accuracy in legacy records, but macro-F1 is much lower due to class imbalance.
- The main gain appears on ASR and HAD at `r=0.3`, while VESUS becomes worse than the old uniform baseline.

## Thermal Smoothing Check

`thermal_autoroute.json` currently only contains LibriSpeech at `r=0.6`.

| Method | Ratio | LibriSpeech WER |
|---|---:|---:|
| AutoRoute no SSS | 0.6 | 10.33 |
| Thermal AutoRoute | 0.6 | 10.62 |

Thermal smoothing still does not help on the available result.

## Important Note on AutoRoute Records

The initial fixed AutoRoute rerun was incomplete because the discrete router emitted `mixed` while the profile table had been renamed to `uniform`, causing skipped samples. Those partial outputs are excluded. The corrected results are now recorded in `fixed_autoroute_no_rope.json`.

## Recommended Default Choices

- If you want the safest overall baseline: use Uniform no SSS at `r=0.3`.
- If you want the current best ASR result at `r=0.3`: use Fixed SoftRoute no RoPE.
- If you want the strongest heavy-pruning ASR baseline at `r=0.6`: use Fixed AutoRoute no RoPE (corrected).