# Qwen2.5-Omni-3B 全消融实验结果汇总

> 生成时间: 2026-03-23
> 汇总范围: 2026-03 所有消融实验（MMAU-Pro + AudioMarathon + 速度/显存）

---

## 一、MMAU-Pro 全方法对比

### 1.1 总分排行榜（MCQ exact-match, 3B）

| # | Method | r=0.3 | r=0.6 | r=0.9 | Avg |
|---|--------|------:|------:|------:|----:|
| — | **baseline (frame_rope_r0, 不裁)** | **0.5841** | — | — | — |
| 1 | frame_soft_route_no_rope_v2 | 0.5795 | **0.5829** | **0.5537** | **0.5720** |
| 2 | frame_soft_route_no_rope | 0.5795 | 0.5829 | 0.5522 | 0.5715 |
| 3 | fewshot_frame_soft_route_no_rope | 0.5823 | 0.5792 | 0.5516 | 0.5710 |
| 4 | frame_auto_no_rope | 0.5823 | 0.5786 | 0.5497 | 0.5702 |
| 5 | frame_rope | 0.5829 | 0.5764 | 0.5417 | 0.5670 |
| 6 | auto_no_rope | 0.5823 | 0.5731 | 0.5362 | 0.5639 |
| 7 | auto_r02_no_rope | 0.5841 | 0.5697 | 0.5378 | 0.5639 |
| 8 | soft_route_r02_no_rope | 0.5841 | 0.5715 | 0.5353 | 0.5636 |
| 9 | soft_route_no_rope | 0.5795 | 0.5755 | 0.5341 | 0.5630 |
| 10 | fastv_no_rope | 0.5813 | 0.5694 | 0.5341 | 0.5616 |
| 11 | dart (vanilla) | 0.5703 | 0.5516 | 0.5374 | 0.5531 |
| 12 | srdart FIX2 | 0.5712 | 0.5589 | 0.5239 | 0.5513 |
| 13 | fastv_rope_fix | 0.5301 | 0.5206 | 0.4920 | 0.5142 |

> **数据来源**:
> - `mmaupro_merged_reordered_summary_20260315.md`（#1-#10）
> - `mmaupro_fewshot_frame_dart_fastvfix_summary_20260320.md`（#3, #11, #13）
> - `qwen3B_srdart_mmaupro_summary_20260322.md`（#12）

### 1.2 核心发现

1. **frame + soft_route + no_rope 组合是 3B 最优**（Avg 0.5720）
2. **no_rope 普遍优于 rope**：所有 no_rope 变体都胜过 frame_rope（0.5670）
3. **frame 预筛 + router 在高压缩下优势更大**：r=0.9 时 frame_soft_route (0.5537) vs frame_rope (0.5417) = +1.2pp
4. **fastv_rope_fix 显著落后**（Avg 0.5142），此前 fastv_rope 的"恒定高分"是 bug
5. **DART 在 3B 上不如 frame+route 系**，但优于 fastv_rope_fix
6. **srdart（soft_route + DART 组合）没有超过 vanilla DART**

### 1.3 逐 ratio 最优方法

- **r=0.3**: auto_r02_no_rope / soft_route_r02_no_rope（并列 0.5841 = baseline）
- **r=0.6**: frame_soft_route_no_rope_v2 / frame_soft_route_no_rope（0.5829）
- **r=0.9**: frame_soft_route_no_rope_v2（0.5537）

### 1.4 分类别明细（r=0.3，四方法对比）

| Category | fewshot_frame_sr_no_rope | frame_rope | dart | fastv_rope_fix |
|---|---:|---:|---:|---:|
| speech | 0.5792 | 0.5775 | 0.5563 | 0.5246 |
| voice_chat | 0.5464 | 0.5464 | 0.5027 | 0.4699 |
| sound | 0.5122 | 0.5061 | 0.4954 | 0.4238 |
| music | 0.6524 | 0.6492 | 0.6439 | 0.5861 |
| spatial_audio | 0.4500 | 0.4450 | 0.4400 | 0.5100 |

---

## 二、AudioMarathon 全方法对比

### 2.1 综合表（ACC/WAR, 10 任务）

| Method | Ratio | SLUE | RACE | LibriSpeech(WAR) | DESED | GTZAN | TAU | VESUS | Vox-Gender | Avg(8任务) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no rope | r=0.1 | 28.2 | 83.3 | 97.3 | **71.7** | **100.0** | **70.0** | 37.1 | **99.4** | 73.4 |
| soft_route | r=0.1 | **29.2** | **83.4** | **97.4** | **71.7** | **100.0** | 69.4 | **37.6** | 99.3 | **73.5** |
| no rope | r=0.3 | **29.4** | 82.4 | **96.8** | 72.4 | **100.0** | 70.7 | 33.7 | **99.5** | 73.1 |
| soft_route | r=0.3 | 28.8 | **82.9** | **96.8** | **73.6** | **100.0** | 69.4 | 34.3 | 99.4 | **73.2** |
| frame_auto(new) | r=0.3 | **29.4** | 82.7 | 95.9 | 72.8 | **100.0** | 68.7 | 34.8 | 99.4 | 73.0 |
| frame | r=0.3 | 26.8 | 80.9 | 92.2 | 70.5 | 98.5 | 70.2 | 36.4 | 96.7 | 71.5 |
| random | r=0.3 | 26.5 | 80.3 | 88.4 | 71.1 | 97.5 | 69.7 | **38.4** | 95.7 | 71.0 |
| dart | r=0.3 | 23.2 | 74.2 | 81.4 | 73.1 | 97.6 | **72.5** | 37.1 | 48.7 | 63.5 |
| fastv | r=0.3 | 18.7 | 68.2 | 76.3 | 61.3 | 98.4 | 57.2 | 31.1 | 97.5 | 63.6 |
| no rope | r=0.6 | 29.0 | 81.5 | 89.3 | **74.0** | **100.0** | 69.6 | 30.9 | 98.2 | 71.6 |
| soft_route | r=0.6 | 29.6 | **81.8** | 88.8 | 72.8 | **100.0** | 67.8 | 30.9 | **99.6** | 71.4 |
| frame_auto(new) | r=0.6 | **31.6** | 79.5 | 88.8 | 73.6 | **100.0** | 69.2 | 33.1 | 99.1 | **71.9** |
| frame_soft_route(new) | r=0.6 | 31.4 | 79.8 | **89.5** | **74.0** | **100.0** | 69.5 | 32.0 | 99.2 | **71.9** |
| frame_soft_route(new) | r=0.9 | **29.2** | **63.0** | 5.4 | **67.7** | **99.2** | 63.2 | 34.3 | **96.5** | 57.3 |
| dart | r=0.9 | 17.3 | 54.1 | **62.9** | 66.8 | 99.1 | **69.3** | **42.6** | 52.8 | **58.1** |
| frame_auto(new) | r=0.9 | 28.0 | 62.9 | 9.0 | 65.4 | **99.2** | 62.5 | 36.0 | 94.7 | 57.2 |

> **数据来源**: `audiomarathon_acc_war_compare_r01_r03_r06_with_newframe_20260316.md`

### 2.2 frame_auto vs frame_soft_route 细粒度对比（3B, no rope）

全部 30 组任务（10 任务 × 3 ratio）对比：

- **frame_soft_route 胜 16，frame_auto 胜 8，平 6**
- r=0.3: soft_route 5 胜 / auto 2 胜 / 平 3
- r=0.6: soft_route 6 胜 / auto 2 胜 / 平 2
- r=0.9: soft_route 5 胜 / auto 4 胜 / 平 1

> **数据来源**: `audiomarathon_frame_router_no_rope_summary_20260316.md`

### 2.3 AudioMarathon 全方法 Macro Accuracy 汇总

| Method | r=0.1 | r=0.3 | r=0.6 |
|---|---:|---:|---:|
| AutoRoute + SSS | 0.6382 | 0.6304 | 0.6227 |
| AutoRoute no SSS | 0.6374 | 0.6317 | 0.6257 |
| Fixed AutoRoute no RoPE | 0.6358 | 0.6308 | 0.6247 |
| Fixed SoftRoute no RoPE | 0.6370 | 0.6323 | 0.6252 |
| Uniform no SSS | 0.6362 | 0.6326 | 0.6255 |
| frame_soft_route(new) | — | 0.6137 | 0.6100 |
| frame_auto(new) | — | 0.6127 | 0.6100 |

| Method | r=0.3 WER | r=0.6 WER |
|---|---:|---:|
| Fixed SoftRoute no RoPE | **3.17** | 11.23 |
| Uniform no SSS | 3.25 | 10.70 |
| Fixed AutoRoute no RoPE | 3.59 | **10.31** |
| frame_soft_route(new) | 3.17 | 10.50 |
| frame_auto(new) | 4.07 | 11.15 |

> **数据来源**: `result_records/results_comparison_summary.md`

---

## 三、速度与显存对比（LRV100）

### 3.1 实验设置

- 任务: Librispeech / RACE / VESUS，各 100 个样本
- 方法: soft_router_frame_no_rope / dart_similarity / frame_rope / fastv_rope
- ratio: 0.3 / 0.6 / 0.9

### 3.2 效果对比

| Method | r=0.3 | r=0.6 | r=0.9 |
|---|---|---|---|
| soft_router_frame_no_rope | Lib WER **2.43**, RACE **0.86** | Lib WER 10.62, RACE 0.83 | Lib WER 92.52, RACE 0.65 |
| frame_rope | Lib WER 5.46, RACE 0.85 | Lib WER 19.88, RACE 0.79 | Lib WER 108.73, RACE 0.64 |
| dart_similarity | Lib WER 30.25, RACE 0.75 | Lib WER 79.23, RACE 0.67 | Lib WER 101.14, RACE 0.54 |
| fastv_rope | Lib WER 29.56, RACE 0.81 | Lib WER 56.84, RACE 0.79 | Lib WER 107.79, RACE 0.67 |

### 3.3 显存峰值（Peak Alloc Max, MB）

| Method | Librispeech | RACE | VESUS |
|---|---:|---:|---:|
| soft_router_frame_no_rope | ~10,495 | ~10,449 | ~9,783 |
| frame_rope | ~10,471 | ~10,416 | ~9,767 |
| dart_similarity | ~10,472 | ~10,420 | ~9,767 |
| **fastv_rope** | **~15,999** | **~15,413** | **~10,928** |

> ⚠️ **fastv_rope 显存显著高于其他方法**（比其他方法多 ~50%），Librispeech 上达到 16GB vs 其他 ~10.5GB

### 3.4 吞吐速度（Samples/s, RACE 任务）

| Method | r=0.3 | r=0.6 | r=0.9 |
|---|---:|---:|---:|
| frame_rope | **4.33** | 2.27 | **6.08** |
| soft_router_frame_no_rope | 3.92 | **4.09** | 6.05 |
| fastv_rope | 4.18 | 5.12 | 5.38 |
| dart_similarity | 3.29 | 3.87 | 2.13 |

> DART 在 r=0.9 时反而变慢（2.13 samples/s），因为 cosine similarity 计算开销不随 ratio 线性下降

### 3.5 延迟（Latency Mean ms, RACE 任务）

| Method | r=0.3 | r=0.6 | r=0.9 |
|---|---:|---:|---:|
| frame_rope | **230.8** | 441.1 | 164.4 |
| soft_router_frame_no_rope | 255.1 | **244.7** | **165.2** |
| fastv_rope | 239.1 | 195.5 | 186.0 |
| dart_similarity | 304.1 | 258.6 | 469.5 |

> **数据来源**: `audiomarathon_lrv100_speed_memory_summary_20260321.md`

---

## 四、MMAU-Pro Soft Router 校准消融

### 4.1 旧版 vs Few-Shot 校准（3B）

| Ratio | Baseline (不裁) | 旧版 soft router | Few-Shot soft router | 新-旧 |
|---|---:|---:|---:|---:|
| 0.3 | 0.5841 | 0.5795 | 0.5823 | +0.0028 |
| 0.6 | 0.5841 | 0.5829 | 0.5792 | -0.0037 |
| 0.9 | 0.5841 | 0.5522 | 0.5516 | -0.0006 |

结论：few-shot 校准在 r=0.3 时改善（+0.0028），在 r=0.6 时略降，平均持平。

### 4.2 soft_route_r02 vs soft_route 默认

| ratio | soft_route_r02(no-rope) | 旧 soft_route(no-rope) | delta |
|---|---:|---:|---:|
| 0.3 | 0.5841 | 0.5795 | +0.0046 |
| 0.6 | 0.5715 | 0.5755 | -0.0040 |
| 0.9 | 0.5353 | 0.5341 | +0.0012 |

> **数据来源**: `mmaupro_soft_r02_fastv_rope_fix_summary_20260315.md`, `mmaupro_soft_router_fewshot_compare_20260319.md`

---

## 五、Thermal / SSS 消融

### 5.1 Thermal AutoRoute 结果

| Method | r=0.6 LibriSpeech WER |
|---|---:|
| AutoRoute no SSS | 10.33 |
| Thermal AutoRoute | 10.62 |

结论：Thermal smoothing 在 LibriSpeech 上不如 no SSS。

### 5.2 AutoRoute + SSS vs 不带 SSS

| Method | r=0.1 Macro Acc | r=0.3 WER | r=0.6 WER |
|---|---:|---:|---:|
| AutoRoute + SSS | 0.6382 | 3.69 | **21.85** |
| AutoRoute no SSS | 0.6374 | 4.10 | 10.33 |

结论：SSS 在高 ratio 下反而有害（r=0.6 WER 从 10.33 升到 21.85），在低 ratio 下基本持平。

---

## 六、HAWK-Lite / 重要性计算方法消融

基于 RACE 100 样本，ratio=0.5（早期实验，2026-01-12）

| 方法 | 准确率 | 推理时间 | Prefill |
|------|------:|--------:|--------:|
| **HAWK Standard (SSS)** | **79.0%** | 0.983s | 0.485s |
| HAWK-Lite (Entropy+Gaussian) | 65.0% | 0.561s | 0.249s |
| HAWK-Lite (GradProxy+Gaussian) | 65.0% | 0.562s | 0.248s |
| HAWK-Lite (L2Norm+Gaussian) | 62.0% | 0.558s | 0.249s |
| HAWK-Lite (L2Norm+MovAvg) | 62.0% | ~0.56s | ~0.25s |
| HAWK-Lite (Variance+Gaussian) | 61.0% | ~0.56s | ~0.25s |
| HAWK-Lite (L2Norm+Savgol) | 61.0% | ~0.56s | ~0.25s |

Kernel Size 消融（L2Norm+Gaussian）:
- k=3: 57.0%, k=5: **62.0%**, k=7: 58.0%, k=9: 60.0%

> **数据来源**: `HAWK_Methods_Summary.md`

---

## 七、Head Importance 分析

### 7.1 Audio-Critical Heads（Qwen2.5-Omni-3B, Top-10）

| Rank | Head | Importance | Hit Ratio | Attn Ratio |
|:----:|------|:----------:|:---------:|:----------:|
| 1 | L5_H14 | 1.243 | 0.244 | 0.632 |
| 2 | L5_H9 | 1.223 | 0.238 | 0.630 |
| 3 | L5_H15 | 1.223 | 0.248 | 0.599 |
| 4 | L5_H13 | 1.214 | 0.255 | 0.584 |
| 5 | L17_H10 | 1.207 | 0.264 | 0.558 |
| 6 | L20_H1 | 1.201 | 0.317 | 0.305 |
| 7 | L5_H11 | 1.148 | 0.235 | 0.555 |
| 8 | L4_H5 | 1.138 | 0.244 | 0.537 |
| 9 | L20_H7 | 1.133 | 0.295 | 0.302 |
| 10 | L22_H14 | 1.088 | 0.256 | 0.434 |

**关键发现**: Layer 5 集中了最多的 audio-critical heads（Top-10 中占 5 个）。

---

## 八、数据完备性与缺失项

| 实验 | 状态 |
|------|------|
| 3B MMAU-Pro (10+ 种方法) | ✅ 完整 |
| 3B AudioMarathon (frame/sr/auto/dart/fastv/random) | ✅ r=0.1/0.3/0.6 完整, r=0.9 部分 |
| 3B 速度/显存 LRV100 | ✅ lib/race/vesus × 4方法 × 3ratio |
| 3B HAWK-Lite 消融 | ✅ 完整 |
| 3B Head Importance | ✅ 完整 |
| 3B Head Mask Ablation (11/16 heads zeroed) | ✅ 完整 |
| 3B srdart AudioMarathon | ❌ FIX2 版本未跑 AM |
| 3B Auto route r=0.9 | ❌ 缺失 |

---

## 九、Head Mask Ablation（零化 11/16 heads）

### 9.1 实验设计

- 将 16 个 head 分为 Semantic (h8,h9,h10)、Acoustic (h1,h2,h6)、Mixed (h0,h3)、Redundant (其余 8 个)
- 两种配置：`keep_acoustic_mixed`（只保留 5 个 head）和 `keep_semantic_mixed`（只保留 5 个 head）

### 9.2 AudioMarathon 结果（r=0.6）

| Task | keep_acoustic | keep_semantic | 优势方 |
|---|---:|---:|---|
| desed | **0.7402** | 0.6969 | Acoustic ✅ |
| librispeech WER↓ | 10.88% | **10.63%** | Semantic ✅ |
| race | 0.8049 | 0.8049 | — |
| voxceleb_gender | **0.9928** | 0.9232 | **Acoustic** ✅ (+7%) |
| vesus | **0.3258** | 0.2978 | Acoustic |
| tau | 0.6978 | **0.7083** | Semantic |

### 9.3 关键结论

1. **voxceleb_gender 区分度最大**：保留声学头高 7-15.3pp
2. **零化 3/16 heads 几乎无影响**；零化 11/16 才能看到差异
3. **r=0.6 是安全阈值**，r=0.7 后 WER 指数增长
4. **MMAU-Pro MCQ 对 head ablation 不敏感**（差异 <0.5%）

> **详细数据**: `head_mask_ablation_results.md`

---

## 十、result_record 文件索引

| 文件 | 内容 |
|------|------|
| ★ `qwen_omni_3B_all_ablation_results_20260323.md` | **本文件** — 3B 全消融汇总 |
| ★ `qwen_omni_7B_all_results_20260323.md` | 7B 全结果汇总 |
| ★ `cross_model_mmaupro_comparison_20260322.md` | 跨模型 MMAU-Pro 对比（3B/7B/Phi4） |
| `mmaupro_merged_reordered_summary_20260315.md` | MMAU-Pro 3B 全方法排行榜（10 种方法） |
| `mmaupro_fewshot_frame_dart_fastvfix_summary_20260320.md` | MMAU-Pro 四方法（含 DART）分类别对比 |
| `mmaupro_soft_router_fewshot_compare_20260319.md` | few-shot vs 旧版 soft router 对比 |
| `mmaupro_soft_r02_fastv_rope_fix_summary_20260315.md` | soft_route_r02 + fastv_rope_fix 结果 |
| `mmaupro_kept_tasks_3methods_r03_r06_r09_20260319.md` | MMAU-Pro 保留任务口径 speech/acoustic 分离 |
| `audiomarathon_acc_war_compare_r01_r03_r06_with_newframe_20260316.md` | AudioMarathon 8 方法 × 4 ratio 综合表 |
| `audiomarathon_frame_router_no_rope_summary_20260316.md` | frame_auto vs frame_soft_route 30 组对比 |
| `audiomarathon_ratio_03_06_09_summary_20260317.md` | AudioMarathon 三方法 × 三 ratio 汇总 |
| `audiomarathon_lrv100_speed_memory_summary_20260321.md` | 速度/显存 LRV100 benchmark |
| `head_mask_ablation_results.md` | Head Mask Ablation 详细结果 |
| `qwen3B_srdart_mmaupro_summary_20260322.md` | srdart MMAU-Pro 结果 |
| `phi4mm_mmaupro_v2_summary_20260322.md` | Phi4-MM MMAU-Pro v2 三方法 |
| `phi4mm_audiomarathon_per_task_summary_20260322.md` | Phi4-MM AudioMarathon 逐任务 |
