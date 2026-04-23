# 跨模型 MMAU-Pro 全方法综合对比（2026-03-23 更新）

> 更新说明:
> - 补充 Qwen 7B auto_route r=0.9 结果 (0.5454)
> - 补充 Phi4MM frame_soft_route 完整结果（已用 MMAU-Pro 标定数据）
> - Phi4MM DART v6 正在运行中 (jobs 13372-74)

---

## 1) Qwen2.5-Omni-3B（MMAU-Pro）

| # | Method | r=0.3 | r=0.6 | r=0.9 | Avg |
|---|--------|------:|------:|------:|----:|
| — | baseline (frame_rope_r0, 无剪枝) | 0.5841 | — | — | — |
| 1 | frame_soft_route_no_rope_v2 | 0.5795 | **0.5829** | **0.5537** | **0.5720** |
| 2 | fewshot_frame_soft_route_no_rope | **0.5823** | 0.5792 | 0.5516 | 0.5710 |
| 3 | frame_auto_no_rope | 0.5823 | 0.5786 | 0.5497 | 0.5702 |
| 4 | frame_rope | 0.5829 | 0.5764 | 0.5417 | 0.5670 |
| 5 | auto_no_rope | 0.5823 | 0.5731 | 0.5362 | 0.5639 |
| 6 | soft_route_no_rope | 0.5795 | 0.5755 | 0.5341 | 0.5630 |
| 7 | fastv_no_rope | 0.5813 | 0.5694 | 0.5341 | 0.5616 |
| 8 | DART (vanilla) | 0.5703 | 0.5516 | 0.5374 | 0.5531 |
| 9 | srdart FIX2 | 0.5712 | 0.5589 | 0.5239 | 0.5513 |
| 10 | fastv_rope_fix | 0.5301 | 0.5206 | 0.4920 | 0.5142 |

**核心发现:**
- frame_soft_route_v2 在 r=0.6/0.9 表现最优
- 高压缩(r=0.9)时, soft_route 比 fastv 高 **+2pp**
- DART 在 3B 上不如 HAWK 系列方法

---

## 2) Qwen2.5-Omni-7B（MMAU-Pro）

| # | Method | r=0.3 | r=0.6 | r=0.9 | Avg |
|---|--------|------:|------:|------:|----:|
| 1 | **DART** | 0.6068 | **0.5945** | **0.5522** | **0.5845** |
| 2 | **soft_route** | 0.6053 | 0.5945 | 0.5531 | 0.5843 |
| 3 | **auto_route** | **0.6077** | 0.5933 | 0.5454 | 0.5821 |

**核心发现:**
- 7B 三种方法差距极小 (Avg 0.5821-0.5845)
- DART 和 soft_route 几乎一致，auto_route 略低 (r=0.9时100%路由到acoustic导致)
- 7B 比 3B 一致高 2-4pp
- ⚠️ 7B AudioMarathon 全部失败（`get_fixed_weights_path` 不支持7B auto mode）

---

## 3) Phi-4-Multimodal（MMAU-Pro）

| # | Method | r=0.3 | r=0.6 | r=0.9 | Avg |
|---|--------|------:|------:|------:|----:|
| 1 | **DART** (NEW) | **0.4857** | **0.4720** | **0.4466** | **0.4681** |
| 2 | **fastv** (no rope) | 0.4747 | 0.4442 | 0.4320 | 0.4503 |
| 3 | **frame** (no rope) | 0.4747 | 0.4409 | 0.4113 | 0.4423 |
| 4 | **frame_soft_route** (no rope) | 0.4740 | 0.4372 | 0.4110 | 0.4407 |

**核心发现:**
- **DART 在 Phi4MM 上表现最好** (Avg 0.4681), 比 fastv 高 +1.8pp
- DART 在所有 ratio 下均领先
- Phi4MM 上 DART > fastv > frame > soft_route

---

## 4) 跨模型排名（r=0.3，按分数降序）

| # | Model | Method | Score |
|---|-------|--------|------:|
| 1 | **Qwen 7B** | auto_route | **0.6077** |
| 2 | **Qwen 7B** | DART | 0.6068 |
| 3 | Qwen 3B | frame_rope | 0.5829 |
| 4 | Qwen 3B | frame_soft_route_v2 | 0.5795 |
| 5 | Qwen 3B | fastv_no_rope | 0.5813 |
| 6 | Qwen 3B | DART | 0.5703 |
| 7 | Phi4MM | fastv (no rope) | 0.4747 |
| 8 | Phi4MM | frame (no rope) | 0.4747 |
| 9 | Phi4MM | frame_soft_route | 0.4740 |

## 5) 跨模型排名（r=0.9，按分数降序）

| # | Model | Method | Score |
|---|-------|--------|------:|
| 1 | **Qwen 7B** | DART | **0.5522** |
| 2 | Qwen 3B | frame_soft_route_v2 | 0.5537 |
| 3 | **Qwen 7B** | auto_route | 0.5454 |
| 4 | Qwen 3B | frame_rope | 0.5417 |
| 5 | Qwen 3B | DART | 0.5374 |
| 6 | Qwen 3B | fastv_no_rope | 0.5341 |
| 7 | Phi4MM | fastv (no rope) | 0.4320 |
| 8 | Phi4MM | frame (no rope) | 0.4113 |
| 9 | Phi4MM | frame_soft_route | 0.4110 |

---

## 6) 性能保持率（r=0.9 / r=0.3）

| Model | Method | r=0.3 | r=0.9 | 保持率 |
|-------|--------|------:|------:|------:|
| Qwen 7B | DART | 0.6068 | 0.5522 | **91.0%** |
| Qwen 7B | auto_route | 0.6077 | 0.5454 | 89.8% |
| Qwen 3B | frame_soft_route_v2 | 0.5795 | 0.5537 | **95.5%** |
| Qwen 3B | DART | 0.5703 | 0.5374 | 94.2% |
| Qwen 3B | fastv_no_rope | 0.5813 | 0.5341 | 91.9% |
| Phi4MM | fastv | 0.4747 | 0.4320 | **91.0%** |
| Phi4MM | frame_soft_route | 0.4740 | 0.4110 | 86.7% |

**结论:** 3B frame_soft_route_v2 保持率最高 (95.5%), 在高压缩下退化最少。

---

## 7) 待完成实验

| 任务 | Job ID | 状态 |
|------|--------|------|
| Phi4MM DART r=0.3/0.6/0.9 | 13372-74 | ⏳ 运行中 |
