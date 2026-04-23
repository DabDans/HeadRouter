# 跨模型 MMAU-Pro 全方法综合对比（2026-03-22）

## 口径说明

- 汇总三个模型上的全部可用 MMAU-Pro 结果
- 指标：MCQ exact-match（官方总分）或 Overall Accuracy（Phi4-MM）
- 按 Avg (r=0.3/0.6/0.9) 排名

## 1) Qwen2.5-Omni-3B（9 种方法）

| # | Method | r=0.3 | r=0.6 | r=0.9 | Avg |
|---|---|---:|---:|---:|---:|
| — | baseline (frame_rope_r0, 不裁) | 0.5841 | — | — | — |
| 1 | fewshot_frame_soft_route_no_rope | **0.5823** | **0.5792** | **0.5516** | **0.5710** |
| 2 | frame_rope | 0.5829 | 0.5764 | 0.5417 | 0.5670 |
| 3 | dart (vanilla) | 0.5703 | 0.5516 | 0.5374 | 0.5531 |
| 4 | srdart FIX2 | 0.5712 | 0.5589 | 0.5239 | 0.5513 |
| 5 | fastv_rope_fix | 0.5301 | 0.5206 | 0.4920 | 0.5142 |

## 2) Qwen2.5-Omni-7B（2 种方法）

| # | Method | r=0.3 | r=0.6 | r=0.9 | Avg |
|---|---|---:|---:|---:|---:|
| 1 | auto_route | **0.6077** | 0.5933 | — | — |
| 2 | DART | 0.6068 | **0.5945** | 0.5522 | 0.5845 |

## 3) Phi4-MM（3 种方法）

| # | Method | r=0.3 | r=0.6 | r=0.9 | Avg |
|---|---|---:|---:|---:|---:|
| 1 | fastv | **0.4747** | **0.4442** | **0.4320** | **0.4503** |
| 2 | frame | 0.4747 | 0.4409 | 0.4113 | 0.4423 |
| 3 | frame_soft_route | 0.4740 | 0.4372 | 0.4110 | 0.4407 |
| — | dart | ❌ 失败 | ❌ 失败 | ❌ 失败 | — |

## 4) 跨模型排名（r=0.3，按分数降序）

| # | Model | Method | Score |
|---|---|---|---:|
| 1 | **Qwen 7B** | auto_route | **0.6077** |
| 2 | Qwen 7B | DART | 0.6068 |
| 3 | Qwen 3B | fewshot_frame_soft_route_no_rope | 0.5823 |
| 4 | Qwen 3B | frame_rope | 0.5829 |
| 5 | Qwen 3B | srdart FIX2 | 0.5712 |
| 6 | Qwen 3B | dart | 0.5703 |
| 7 | Qwen 3B | fastv_rope_fix | 0.5301 |
| 8 | Phi4-MM | fastv | 0.4747 |
| 9 | Phi4-MM | frame | 0.4747 |
| 10 | Phi4-MM | frame_soft_route | 0.4740 |

## 5) 关键结论

1. **模型规模影响最大**：7B > 3B > Phi4-MM，差距远大于方法间差异。
2. **3B 最佳方法**：fewshot_frame_soft_route_no_rope（Avg 0.5710）。
3. **7B 效果显著**：即便使用简单 DART，7B 在 r=0.9 时（0.5522）也与 3B 最佳方法的 r=0.9 持平。
4. **Phi4-MM 整体偏低**（~0.44-0.47），且三种方法之间几乎无差异。
5. **DART 在 Phi4 上不可用**（PEFT bug），需要修复。

## 6) 待办

- [ ] 补跑：Qwen 7B auto_route r=0.9
- [ ] 补跑：Qwen 7B AudioMarathon（修复模型加载问题）
- [ ] 修复：Phi4-MM DART PEFT 兼容性
- [ ] 补跑：srdart FIX2 AudioMarathon
- [ ] 调参：7B auto_route sel_spread 阈值（当前路由无区分度）
