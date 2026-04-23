# AudioMarathon 0.3/0.6/0.9 汇总（2026-03-17）

## 说明

- 汇总对象：`frame_soft_route + no rope`、`no rope`、`离散 auto route`。
- 比较 ratio：`0.3 / 0.6 / 0.9`。
- 口径分为两部分：
  - 表 A：`Avg(8任务平均, 不含 HAD)` 与 `LibriSpeech WAR(=100-WER)`。
  - 表 B：`Macro Acc(9个非 ASR 任务)` 与 `LibriSpeech WER`。
- `离散 auto route` 明确不包含 `frame_auto` 或 `frame_soft_route`。

## 表 A：Avg + WAR（来自总对比表）

| Method | r=0.3 | r=0.6 | r=0.9 |
|---|---:|---:|---:|
| frame_soft_route + no rope | Avg `73.2`, WAR `96.8` | Avg `71.9`, WAR `89.5` | Avg `57.3`, WAR `5.4` |
| no rope | Avg `73.1`, WAR `96.8` | Avg `71.6`, WAR `89.3` | 缺失 |
| auto route（离散） | 缺失（该表无离散 auto 行） | 缺失（该表无离散 auto 行） | 缺失 |

## 表 B：Macro Acc + WER（用于离散 auto route）

| Method | r=0.3 | r=0.6 | r=0.9 |
|---|---:|---:|---:|
| frame_soft_route + no rope | Macro `0.6137`, WER `3.17` | Macro `0.6100`, WER `10.50` | Macro `0.5730`, WER `94.63` |
| no rope | 缺失（当前未整理成该口径） | 缺失（当前未整理成该口径） | 缺失 |
| auto route（离散, fixed） | Macro `0.6308`, WER `3.59` | Macro `0.6247`, WER `10.31` | 缺失 |

## 数据完备性

- `frame_soft_route + no rope`：`0.3/0.6/0.9` 齐全。
- `no rope`：有 `0.3/0.6`，`0.9` 缺失。
- `离散 auto route`：有 `0.3/0.6`，`0.9` 缺失。

## 来源文件

- `Other_codes/result_record/audiomarathon_acc_war_compare_r01_r03_r06_with_newframe_20260316.md`
- `Other_codes/result_record/audiomarathon_frame_router_no_rope_summary_20260316.md`
- `Other_codes/src/Qwen_2.5_Omni/HAWK_exp/result_records/fixed_autoroute_no_rope.json`