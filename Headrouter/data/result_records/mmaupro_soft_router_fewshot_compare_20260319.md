# MMAU-Pro Soft Router Few-Shot 对比汇总（2026-03-19）

## 1. 对比对象

- Baseline（不裁剪）：`frame_rope_r0`
- 旧版 soft router（全量校准口径）：`frame_soft_router_no_rope`
- 新版 soft router（few-shot 无泄漏校准）：`fewshot_frame_soft_router_no_rope`

## 2. 核验到的官方结果（来自日志）

| Ratio | Baseline (r=0, frame) | 旧版 soft router | 新版 few-shot soft router | 新版-旧版 | 新版-Baseline |
|---|---:|---:|---:|---:|---:|
| 0.3 | 0.5841 | 0.5795 | 0.5823 | +0.0028 | -0.0018 |
| 0.6 | 0.5841 | 0.5829 | 0.5792 | -0.0037 | -0.0049 |
| 0.9 | 0.5841 | 0.5522 | 0.5516 | -0.0006 | -0.0325 |
| Avg(0.3/0.6/0.9) | 0.5841 | 0.5715 | 0.5710 | -0.0005 | -0.0131 |

## 3. 结论

1. few-shot 无泄漏校准后，`r=0.3` 明显回升（+0.0028），接近不裁剪基线（仅差 -0.0018）。
2. `r=0.6` 与 `r=0.9` 均小幅下降，尤其 `r=0.6` 降幅更明显（-0.0037）。
3. 三个 ratio 平均看，新版较旧版基本持平但略低（-0.0005）。
4. 与不裁剪基线相比，主要差距集中在高压缩 `r=0.9`（-0.0325）。

## 4. 关于你提供的旧版 0.5537 口径

你先前口径里 `r=0.9` 旧版写的是 `0.5537`（对应 `frame_soft_route_no_rope_v2` 汇总口径）。

- 若用 `0.5537` 作为旧版，则新版 `0.5516` 的差值为 **-0.0021**。
- 若用当前这批原始旧日志 `0.5522`，则差值为 **-0.0006**。

因此结论不变：新版在 `r=0.3` 改善，但在 `r=0.6/0.9` 没有超过旧版。

## 5. 结果来源

- `Other_codes/src/Qwen_2.5_Omni/HAWK_exp/logs/mmaupro_frame_noprune/mmau_frame_rope_r0_12284.out`
- `Other_codes/src/Qwen_2.5_Omni/HAWK_exp/logs/mmaupro_frame_soft_route/mmau_frame_soft_router_no_rope_r0.3_10328.out`
- `Other_codes/src/Qwen_2.5_Omni/HAWK_exp/logs/mmaupro_frame_soft_route/mmau_frame_soft_router_no_rope_r0.6_10329.out`
- `Other_codes/src/Qwen_2.5_Omni/HAWK_exp/logs/mmaupro_frame_soft_route/mmau_frame_soft_router_no_rope_r0.9_10330.out`
- `Other_codes/src/Qwen_2.5_Omni/HAWK_exp/logs/mmaupro_fewshot_centers/mmau_fewshot_frame_soft_router_no_rope_r0.3_12316.out`
- `Other_codes/src/Qwen_2.5_Omni/HAWK_exp/logs/mmaupro_fewshot_centers/mmau_fewshot_frame_soft_router_no_rope_r0.6_12317.out`
- `Other_codes/src/Qwen_2.5_Omni/HAWK_exp/logs/mmaupro_fewshot_centers/mmau_fewshot_frame_soft_router_no_rope_r0.9_12318.out`
- `Other_codes/result_record/mmaupro_merged_reordered_summary_20260315.md`
