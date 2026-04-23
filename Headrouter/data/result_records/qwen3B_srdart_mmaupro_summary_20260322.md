# Qwen 3B SoftRoute-DART (srdart) MMAU-Pro 结果汇总

## 口径说明

- 模型：**Qwen2.5-Omni-3B**
- 时间：2026-03-21 ~ 2026-03-22
- 方法：soft_route_dart_no_rope（SoftRoute 与 DART 的结合，用 soft-router 选 profile + DART 相似度裁剪）
- 版本：
  - **原始版 (v0)**：`SoftRoute_DART_NoRope_20260321_192851`，结果均为 0.5841 = 无裁剪 baseline，说明有 bug（实际未 prune）
  - **FIX2 版 (最终)**：`SoftRoute_DART_NoRope_FIX2_20260321_221457`，修复后的正确结果
- ratio：0.3 / 0.6 / 0.9

## 1) 总分（MCQ Exact-Match）

| 版本 | r=0.3 | r=0.6 | r=0.9 | Avg |
|---|---:|---:|---:|---:|
| srdart (v0，有 bug) | 0.5841 | 0.5841 | 0.5841 | 0.5841 |
| **srdart FIX2（最终）** | **0.5712** | **0.5589** | **0.5239** | **0.5513** |

### 与其他 3B 方法对比

| Method | r=0.3 | r=0.6 | r=0.9 | Avg |
|---|---:|---:|---:|---:|
| fewshot_frame_soft_route_no_rope | **0.5823** | **0.5792** | **0.5516** | **0.5710** |
| frame_rope | 0.5829 | 0.5764 | 0.5417 | 0.5670 |
| dart (vanilla) | 0.5703 | 0.5516 | 0.5374 | 0.5531 |
| **srdart FIX2** | 0.5712 | 0.5589 | 0.5239 | 0.5513 |
| fastv_rope_fix | 0.5301 | 0.5206 | 0.4920 | 0.5142 |

### 关键发现

1. srdart FIX2 平均分 0.5513，介于 dart (0.5531) 和 fastv_rope_fix (0.5142) 之间。
2. srdart 没有超过 vanilla dart，说明 soft-route + DART 的组合在 MMAU-Pro 上没有带来增益。
3. r=0.3 时 srdart 与 dart 几乎持平（0.5712 vs 0.5703），但 r=0.9 时 srdart 更差（0.5239 vs 0.5374）。

## 2) srdart AudioMarathon 结果（原始版 v0，仅供参考）

srdart v0 AM 的最后一个任务（VoxCeleb Gender）结果：

| Metric | r=0.3 | r=0.6 | r=0.9 |
|---|---:|---:|---:|
| Vox Gender Acc | 0.9928 | 0.9826 | 0.8955 |
| Route distribution | semantic-heavy: 874, acoustic-heavy: 15, uniform: 87 | 同左 | 同左 |

**注意**：v0 AM 结果可能也有裁剪 bug，需对照 FIX2 版本解读。FIX2 只跑了 MMAU-Pro，**没有跑 AudioMarathon**。

## 3) 数据来源

- 原始版日志：`HAWK_exp/logs/soft_route_dart_no_rope_20260321_192851/`
- FIX2 日志：`HAWK_exp/logs/soft_route_dart_no_rope_fix2_20260321_221457/`
- FIX2 结果 JSON：`HAWK_exp/SoftRoute_DART_NoRope_FIX2_20260321_221457/mmaupro/`
- 原始版 MMAU-Pro JSON：`HAWK_exp/SoftRoute_DART_NoRope_20260321_192851/mmaupro/`
- 原始版 AM JSON：`HAWK_exp/SoftRoute_DART_NoRope_20260321_192851/audiomarathon/`
