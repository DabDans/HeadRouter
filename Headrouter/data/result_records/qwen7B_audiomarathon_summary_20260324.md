# Qwen2.5-Omni-7B AudioMarathon 全方法结果汇总

> 生成时间: 2026-03-24
> Tasks: desed, gtzan, had, librispeech, race, slue, tau, vesus, vox_age, vox_gender

---

## 一、逐 Task 结果（取最后一行 Accuracy/WER/F1）

任务顺序: desed → gtzan → had → librispeech → race → slue → tau → vesus → vox_age → vox_gender

### soft_router_rope (HAWK frame_soft_route + RoPE)

| Task | r=0.3 | r=0.6 | r=0.9 |
|------|------:|------:|------:|
| desed (Acc) | 0.7756 | 0.7874 | 0.7598 |
| gtzan (Acc) | 0.9917 | 0.9917 | 0.9833 |
| had (F1) | 0.3576 | 0.3369 | 0.3333 |
| librispeech (WER↓) | 41.46% | 101.51% | 133.81% |
| race (Acc) | 0.8366 | 0.7488 | 0.6549 |
| slue (Acc) | 0.2755 | 0.2673 | 0.2694 |
| tau (Acc) | 0.7284 | 0.7066 | 0.6707 |
| vesus (Acc) | 0.4719 | 0.4944 | 0.5000 |
| vox_age (F1) | 0.2789 | 0.2730 | 0.2593 |
| vox_gender (F1) | 0.9949 | 0.9949 | 0.9898 |

### fastv_rope (HAWK uniform + RoPE)

| Task | r=0.3 | r=0.6 | r=0.9 |
|------|------:|------:|------:|
| desed (Acc) | 0.7756 | 0.7874 | 0.7520 |
| gtzan (Acc) | 0.9917 | 0.9833 | 0.9667 |
| had (F1) | 0.3609 | 0.3438 | 0.3333 |
| librispeech (WER↓) | 44.70% | 113.11% | 98.20% |
| race (Acc) | 0.8341 | 0.7183 | 0.6427 |
| slue (Acc) | 0.2755 | 0.2571 | 0.2531 |
| tau (Acc) | 0.7301 | 0.7100 | 0.6454 |
| vesus (Acc) | 0.4719 | 0.5112 | 0.4607 |
| vox_age (F1) | 0.2738 | 0.2540 | 0.3056 |
| vox_gender (F1) | 0.9939 | 0.9928 | 0.9928 |

### frame_rope (pure uniform sampling + RoPE)

| Task | r=0.3 | r=0.6 | r=0.9 |
|------|------:|------:|------:|
| desed (Acc) | 0.7953 | 0.7835 | 0.7323 |
| gtzan (Acc) | 0.9917 | 0.9917 | 0.9917 |
| had (F1) | 0.3939 | 0.3507 | 0.3333 |
| librispeech (WER↓) | **5.08%** | **17.78%** | 122.63% |
| race (Acc) | **0.8707** | **0.8378** | 0.6610 |
| slue (Acc) | 0.2755 | 0.2755 | 0.2735 |
| tau (Acc) | 0.7170 | 0.7127 | 0.6620 |
| vesus (Acc) | 0.4157 | 0.3933 | 0.4326 |
| vox_age (F1) | 0.2922 | 0.2593 | 0.2475 |
| vox_gender (F1) | 0.9949 | 0.9928 | 0.9928 |

### random (random token selection)

| Task | r=0.3 | r=0.6 | r=0.9 |
|------|------:|------:|------:|
| desed (Acc) | 0.7874 | 0.7717 | 0.7638 |
| gtzan (Acc) | 0.9833 | 0.9917 | 0.9917 |
| had (F1) | 0.4097 | 0.3438 | 0.3333 |
| librispeech (WER↓) | **8.54%** | 30.69% | 126.15% |
| race (Acc) | **0.8695** | 0.8183 | 0.6549 |
| slue (Acc) | 0.2735 | 0.2653 | 0.2796 |
| tau (Acc) | 0.7249 | 0.7249 | 0.6891 |
| vesus (Acc) | 0.4438 | 0.4494 | 0.4438 |
| vox_age (F1) | 0.3031 | 0.2834 | 0.2706 |
| vox_gender (F1) | 0.9949 | 0.9928 | 0.9939 |

---

## 二、核心指标汇总

### Librispeech WER (↓ 越低越好)

| Method | r=0.3 | r=0.6 | r=0.9 |
|--------|------:|------:|------:|
| **frame_rope** | **5.08%** | **17.78%** | 122.63% |
| **random** | 8.54% | **30.69%** | 126.15% |
| soft_router_rope | 41.46% | 101.51% | 133.81% |
| fastv_rope | 44.70% | 113.11% | **98.20%** |

> frame 和 random 在 r=0.3 时 WER 远低于 router 方法（5%/8.5% vs 41%/45%）

### RACE Accuracy

| Method | r=0.3 | r=0.6 | r=0.9 |
|--------|------:|------:|------:|
| **frame_rope** | **0.8707** | **0.8378** | 0.6610 |
| **random** | **0.8695** | 0.8183 | 0.6549 |
| soft_router_rope | 0.8366 | 0.7488 | 0.6549 |
| fastv_rope | 0.8341 | 0.7183 | 0.6427 |

### VoxGender F1

| Method | r=0.3 | r=0.6 | r=0.9 |
|--------|------:|------:|------:|
| soft_router_rope | **0.9949** | **0.9949** | 0.9898 |
| random | 0.9949 | 0.9928 | **0.9939** |
| frame_rope | 0.9949 | 0.9928 | 0.9928 |
| fastv_rope | 0.9939 | 0.9928 | 0.9928 |

---

## 三、关键发现

1. **frame_rope 在语义任务(ASR/阅读)上大幅领先**: librispeech WER r=0.3 仅 5.08% vs soft_router 41.46%
2. **random token prune 表现出奇地好**: r=0.3 WER 8.54%, RACE 0.8695, 接近 frame 水平
3. **soft_router 和 fastv 在语义任务上表现差**: WER 都 >40%（r=0.3），说明 HAWK attention-based selection 在 7B 上会错误丢弃语义信息
4. **声学任务差异不大**: desed, slue, tau 各方法相近
5. **高压缩(r=0.9)所有方法都崩**: WER 全部 >98%

> ⚠️ **7B auto_route 在 MMAU-Pro 上100%路由到 acoustic-heavy**，导致语义任务(ASR)严重退化
> 这解释了为什么 soft_router_rope 在 AM 上 WER 远高于 frame

---

## 四、数据来源

- `logs/7B_audiomarathon/am7B_soft_router_rope_r0p3_13390.out` 等
- `logs/7B_audiomarathon/am7B_fastv_rope_r0p3_13391.out` 等
- `logs/7B_audiomarathon/am7B_frame_rope_r0p3_13392.out` 等
- `logs/7B_audiomarathon/am7B_random_r0p3_13404.out` 等
