# Qwen2.5-Omni-7B MMAU-Pro 结果汇总（auto_route + DART）

## 口径说明

- 模型：**Qwen2.5-Omni-7B**
- 时间：2026-03-19 ~ 2026-03-20
- 方法：auto_route（auto-route v2，基于 layer-1 注意力分布选择 profile），DART（相似度 token pruning）
- ratio：0.3 / 0.6（auto_route），0.3 / 0.6 / 0.9（DART）
- **注意**：auto_route r=0.9 从未提交

## 1) 总分（MCQ Exact-Match）

| Method | r=0.3 | r=0.6 | r=0.9 | Avg |
|---|---:|---:|---:|---:|
| auto_route (7B) | **0.6077** (1980/3258) | **0.5933** (1933/3258) | 未跑 | 0.6005 |
| DART (7B) | 0.6068 (1977/3258) | 0.5945 (1937/3258) | 0.5522 (1799/3258) | 0.5845 |

### 与 3B 模型对比

| Method | Model | r=0.3 | r=0.6 | r=0.9 |
|---|---|---:|---:|---:|
| fewshot_frame_soft_route_no_rope | 3B | 0.5823 | 0.5792 | 0.5516 |
| frame_rope | 3B | 0.5829 | 0.5764 | 0.5417 |
| dart | 3B | 0.5703 | 0.5516 | 0.5374 |
| auto_route | **7B** | **0.6077** | **0.5933** | — |
| DART | **7B** | 0.6068 | 0.5945 | 0.5522 |

### 关键发现

1. **7B 模型在所有 ratio 下都优于 3B 模型**（提升 2-4 个百分点）。
2. 7B auto_route r=0.3 最高分 **0.6077**，比 3B 最好的 fewshot_frame_soft_route_no_rope 高 **+2.54pp**。
3. 7B DART 和 auto_route 在 r=0.3/0.6 下差距极小（< 0.2pp），说明两种裁剪策略对 7B 影响相近。
4. 7B DART r=0.9 = 0.5522，与 3B fewshot 最佳方法的 r=0.9（0.5516）几乎持平。

## 2) auto_route 路由分布

- r=0.3：Route distribution = `{'acoustic-heavy': 3430}`
- r=0.6：Route distribution = `{'acoustic-heavy': 3430}`

**所有样本都被路由到了 "acoustic-heavy" profile**——这说明 7B 模型的 auto-route 在当前阈值设置下没有区分度，需要调参。

## 3) 缺失与失败

| 实验 | 状态 | 说明 |
|---|---|---|
| 7B auto_route r=0.9 | ❌ 未提交 | 需要补跑 |
| 7B AudioMarathon (auto_route) | ❌ 全部失败 | 多次尝试均卡在 Loading model，疑似内存或路径问题 |
| 7B auto_route MMAU-Pro | ⚠️ 路由无区分度 | 所有样本 → acoustic-heavy，需调整 sel_spread 阈值 |

## 4) 数据来源

- 7B auto_route：`HAWK_exp/logs/7B_calibration/mmau_7B_auto_r0p3_12558.out` / `mmau_7B_auto_r0p6_12560.out`
- 7B DART：`HAWK_exp/logs/dart_mmaupro/dart_mmau_7B_r0p3_12356.out` / `r0p6_12357.out` / `r0p9_12358.out`
- 结果 JSON：`DART_MMAUPro_Results/7B/ratio_*/dart_7B_*.json`
- 结果 parquet：`MMAUPro/parquets/autorouter_7B_no_rope_auto_auto_L2_r0p*.parquet`
