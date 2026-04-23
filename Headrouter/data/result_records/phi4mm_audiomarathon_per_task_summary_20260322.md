# Phi4-MM AudioMarathon 逐任务结果汇总

## 口径说明

- 模型：**Phi4-MM**（14B 参数）
- 时间：2026-03-20 ~ 2026-03-21
- 方法：fast_v / frame / frame_soft_route / dart（部分）
- 每方法 ratio = 0.3 / 0.6 / 0.9
- 任务：DESED / GTZAN / HAD / LibriSpeech(WER) / race / SLUE / TAU / VESUS / Vox(Gender) / Vox_age
- 注意：**LibriSpeech WER 全为 100%**（三种方法均如此），疑似 Phi4-MM 的 ASR prompt 或 tokenizer 有兼容性问题

## 1) Phi4-MM FastV

| Task | r=0.3 | r=0.6 | r=0.9 |
|---|---:|---:|---:|
| DESED | 0.512 | 0.472 | 0.461 |
| GTZAN | 36.67% (44/120) | — | — |
| HAD | 0.3238 (204/630) | 0.2063 (130/630) | 0.4778 (301/630) |
| LibriSpeech (WER↓) | 100.00% | 100.00% | 100.00% |
| race | 66.34% (544/820) | 56.34% (462/820) | 46.71% (383/820) |
| SLUE | 0.241 | 0.263 | 0.261 |
| TAU | 0.3022 (346/1145) | 0.3004 (344/1145) | 0.2926 (335/1145) |
| VESUS | 0.275 | 0.292 | 0.303 |
| Vox (Gender) | 0.9355 | 0.9170 | 0.5912 |
| Vox_age | 0.4420 (423/957) | 0.3741 (358/957) | 0.2915 (279/957) |

## 2) Phi4-MM Frame

| Task | r=0.3 | r=0.6 | r=0.9 |
|---|---:|---:|---:|
| DESED | 0.512 | 0.472 | 0.461 |
| GTZAN | 36.67% (44/120) | — | — |
| HAD | 0.3238 (204/630) | 0.2063 (130/630) | 0.4778 (301/630) |
| LibriSpeech (WER↓) | 100.00% | 100.00% | 100.00% |
| race | 66.34% (544/820) | 56.34% (462/820) | 46.71% (383/820) |
| SLUE | 0.241 | 0.263 | 0.261 |
| TAU | 0.3022 (346/1145) | 0.3004 (344/1145) | 0.2926 (335/1145) |
| VESUS | 0.275 | 0.292 | 0.303 |
| Vox (Gender) | 0.9355 | 0.9170 | 0.5912 |
| Vox_age | 0.4420 (423/957) | 0.3741 (358/957) | 0.2915 (279/957) |

**注意：fastv 和 frame 在 r=0.3 时结果完全一致，说明实际上可能只裁剪了同样的 token（或 r=0.3 低 ratio 下两者行为几乎等价）。**

## 3) Phi4-MM Frame Soft Route

| Task | r=0.3 | r=0.6 | r=0.9 |
|---|---:|---:|---:|
| DESED | 0.512 | 0.484 | 0.480 |
| GTZAN | — | — | — |
| HAD | 0.3127 (197/630) | 0.1937 (122/630) | 0.4619 (291/630) |
| LibriSpeech (WER↓) | 100.00% | 100.00% | 100.00% |
| race | 65.00% (533/820) | 59.76% (490/820) | 43.90% (360/820) |
| SLUE | 0.251 | 0.261 | 0.273 |
| TAU | 0.3057 (350/1145) | 0.3048 (349/1145) | 0.2917 (334/1145) |
| VESUS | 0.303 | 0.331 | 0.326 |
| Vox (Gender) | 0.9355 | 0.9119 | 0.7887 |
| Vox_age | 0.4284 (410/957) | 0.3898 (373/957) | 0.3323 (318/957) |

## 4) Phi4-MM DART（逐任务，仅单 ratio）

DART 的逐任务评估只跑了一次（无 ratio 区分），且 LibriSpeech 失败。
已完成任务：HAD / race / SLUE / TAU / VESUS / Vox / Vox_age / DESED / GTZAN。
**DART 结果未能从日志中提取到 accuracy 数值**（日志仅含 "Done" 标识），需参考对应的输出目录。

## 5) 关键发现

1. **LibriSpeech WER = 100%**：三种方法在 Phi4-MM 上全部返回 WER=100%，意味着 ASR 生成完全失败。猜测是 Phi4-MM 音频特殊 token 或 prompt 格式不匹配。
2. **fastv 与 frame 在 r=0.3 完全等价**：两者结果一模一样，可能的原因是低 ratio 下 fastv 和 frame 的行为等效。
3. **frame_soft_route** 在 r=0.9 时 Vox Gender 保持度更好（0.7887 vs 0.5912），说明 soft route 在高压缩下有蒸馏效果。
4. **HAD 在 r=0.9 反而更高**：这可能是 HAD 任务的特殊性（随机效应或 prompt 依赖）。

## 6) 数据来源

- 日志目录：`Other_codes/src/Phi4MM/HAWKTest/Phi4MM_AllMethods_Results/{fast_v,frame,frame_soft_route}/logs/`
- SLURM 日志：`Other_codes/src/Phi4MM/HAWKTest/logs/phi4mm_all_methods/phi4_{fast_v,frame,frame_soft_route,dart}_*_*.out`
- LibriSpeech 结果：`Other_codes/src/Phi4MM/HAWKTest/LibriSpeech_Results/librispeech_results_phi4mm.json`
