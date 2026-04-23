# Head Mask Ablation 实验结果

## 实验设计

**模型**: Qwen2.5-Omni-3B (16 attention heads, 36 layers)

**Head 分类** (基于 AudioMarathon dual-head ablation):
- Semantic: h8, h9, h10 (3个)
- Acoustic: h1, h2, h6 (3个)
- Mixed: h0, h3 (2个)
- Redundant: h4, h5, h7, h11-h15 (8个)

**Masking 方法**: 在所有 36 层的 attention 输出中，将指定 head 的输出 tensor 强制置零（在 o_proj 之前执行），同时在 token 选择阶段也将对应 head 权重置 0。

### 配置说明

| 配置 | 保留的 Head | 零化数量 |
|---|---|---|
| `zero_keep_semantic_mixed` | h0, h3, h8, h9, h10 (5个) | 11个 |
| `zero_keep_acoustic_mixed` | h0, h1, h2, h3, h6 (5个) | 11个 |

---

## 1. AudioMarathon 完整结果（零化 11/16 heads）

### r=0.6

| Task | keep_acoustic | keep_semantic | 差值 | 优势方 |
|---|---|---|---|---|
| desed (声学分类) | **0.7402** | 0.6969 | +0.0433 | Acoustic ✅ |
| gtzan (音乐分类) | 1.0000 | 1.0000 | 0.0000 | — |
| had (F1, 假音检测) | 0.3333 | 0.3333 | 0.0000 | — |
| librispeech (WER↓) | 10.88% | **10.63%** | -0.25% | Semantic ✅ |
| race (阅读理解) | 0.8049 | 0.8049 | 0.0000 | — |
| slue (情感) | **0.2837** | 0.2796 | +0.0041 | Acoustic |
| tau (场景分类) | 0.6978 | **0.7083** | -0.0105 | Semantic |
| vesus (情感) | **0.3258** | 0.2978 | +0.0280 | Acoustic |
| voxceleb_age (年龄) | **0.2947** | 0.2894 | +0.0053 | Acoustic |
| voxceleb_gender (性别) | **0.9928** | 0.9232 | **+0.0696** | **Acoustic** ✅ |

### r=0.9

| Task | keep_acoustic | keep_semantic | 差值 | 优势方 |
|---|---|---|---|---|
| desed (声学分类) | **0.6772** | 0.6457 | +0.0315 | Acoustic ✅ |
| gtzan (音乐分类) | 0.9917 | **1.0000** | -0.0083 | Semantic |
| had (F1, 假音检测) | 0.3333 | 0.3333 | 0.0000 | — |
| librispeech (WER↓) | 94.72% | **90.44%** | -4.28% | Semantic ✅ |
| race (阅读理解) | 0.6183 | **0.6354** | -0.0171 | Semantic ✅ |
| slue (情感) | **0.2898** | 0.2857 | +0.0041 | Acoustic |
| tau (场景分类) | 0.6341 | **0.6847** | -0.0506 | **Semantic** ✅ |
| vesus (情感) | **0.3596** | 0.3539 | +0.0057 | Acoustic |
| voxceleb_age (年龄) | **0.2926** | 0.2894 | +0.0032 | Acoustic |
| voxceleb_gender (性别) | **0.9785** | 0.8258 | **+0.1527** | **Acoustic** ✅ |

---

## 2. Librispeech WER 随 Pruning Ratio 变化

| Ratio | keep_acoustic (WER↓) | keep_semantic (WER↓) | 差异 |
|---|---|---|---|
| 0.6 | 10.88% | **10.63%** | sem 好 0.25% |
| 0.7 | 22.53% | **19.20%** | sem 好 3.33% |
| 0.8 | 47.60% | **40.40%** | sem 好 7.20% |
| 0.9 | 94.72% | **90.44%** | sem 好 4.28% |
| 正常(无mask) | ~3.7% | ~3.7% | — |

**趋势**: WER 近似指数增长，拐点在 r=0.7 附近。保留语义头在所有 ratio 下 ASR 都更好，差异在 r=0.8 最大 (7.2%)。

---

## 3. MMAU-Pro MCQ 结果

| 配置 | r=0.6 | r=0.9 |
|---|---|---|
| keep_acoustic_mixed | 0.5829 | 0.5522 |
| keep_semantic_mixed | 0.5801 | 0.5491 |

**结论**: MMAU-Pro (MCQ 格式) 对 head ablation 不敏感，差异 < 0.5%。

---

## 4. 此前的 Level 1 实验（仅零化 3 heads）

### v1: 仅 token 选择权重零化（无 feature ablation）

| 配置 | Masked | MMAU r=0.3 | MMAU r=0.6 |
|---|---|---|---|
| zero_mask_acoustic | h1,h2,h6 (3) | 0.5804 | 0.5773 |
| zero_mask_semantic | h8,h9,h10 (3) | 0.5813 | 0.5755 |

### v2: token 选择 + feature ablation

| 配置 | Masked | MMAU r=0.3 | MMAU r=0.6 |
|---|---|---|---|
| zero_mask_acoustic | h1,h2,h6 (3) | 0.5823 | 0.5773 |
| zero_mask_semantic | h8,h9,h10 (3) | 0.5832 | 0.5755 |

**结论**: 仅零化 3/16 heads 时，差异 < 0.3%，冗余度太高。

---

## 关键结论

1. **voxceleb_gender 是区分度最大的任务**: 保留声学头比保留语义头高 7% (r=0.6) 到 15.3% (r=0.9)，说明性别识别强依赖声学头。

2. **零化 3 heads 几乎无影响**，需要零化 11/16 heads 才能看到明显差异。

3. **r=0.6 是安全阈值**，r=0.7 开始 WER 明显恶化（×2），r=0.9 彻底崩溃（WER > 90%）。

4. **声学任务倾向声学头**: desed、vesus、voxceleb_gender、voxceleb_age 在保留声学头时表现更好。

5. **语义任务倾向语义头**: librispeech (ASR)、tau、race 在保留语义头时表现更好。

6. **MMAU-Pro MCQ 格式对 head ablation 不敏感**，不适合做 ablation study 的评估指标。
