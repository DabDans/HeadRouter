# Qwen2.5-Omni-7B 全实验结果汇总

> 更新时间: 2026-03-23 17:50
> 汇总范围: 2026-03-19 ~ 2026-03-23

---

## 一、MMAU-Pro 结果

### 1.1 总分（MCQ Exact-Match）

| Method | r=0.3 | r=0.6 | r=0.9 | Avg |
|--------|------:|------:|------:|----:|
| **auto_route** | **0.6077** | 0.5933 | 0.5454 | 0.5821 |
| **DART** | 0.6068 | **0.5945** | **0.5522** | **0.5845** |
| **soft_route** (NEW) | 0.6053 | 0.5945 | 0.5531 | 0.5843 |

> soft_route 数据来源: `logs/7B_softrouter_calibration/mmau_7B_sr_r0p3_13284.out` 等

### 1.2 与 3B 模型对比

| Method | Model | r=0.3 | r=0.6 | r=0.9 | Avg |
|--------|-------|------:|------:|------:|----:|
| auto_route | **7B** | **0.6077** | 0.5933 | 0.5454 | 0.5821 |
| DART | **7B** | 0.6068 | **0.5945** | 0.5522 | **0.5845** |
| soft_route | **7B** | 0.6053 | 0.5945 | **0.5531** | 0.5843 |
| frame_soft_route_v2 | 3B | 0.5795 | 0.5829 | 0.5537 | 0.5720 |
| frame_rope | 3B | 0.5829 | 0.5764 | 0.5417 | 0.5670 |
| dart (vanilla) | 3B | 0.5703 | 0.5516 | 0.5374 | 0.5531 |

### 1.3 关键发现

1. **7B 三种方法 (auto_route, DART, soft_route) 在 Avg 上差距极小** (0.5821-0.5845)
2. **7B soft_route r=0.9 = 0.5531**，与 DART (0.5522) 和 3B 最佳 (0.5537) 几乎持平
3. 7B 比 3B 一致高 2-4pp（r=0.3 时 ~0.60 vs ~0.58）
4. **r=0.9 时 3B frame_soft_route_v2 (0.5537) 竟微超 7B auto_route (0.5454)**

### 1.4 Auto-Route 路由分布异常

> ⚠️ 7B auto_route 所有样本 100% 路由到 acoustic-heavy profile，无区分度
> soft_route 使用 Gaussian 加权混合，自动缓解了这个问题

---

## 二、AudioMarathon 结果

### ❌ 7B AudioMarathon 全部失败

| Run | Error |
|-----|-------|
| am_7B_auto_r0p3_12375 | `source: not found` (脚本格式) |
| am_7B_auto_r0p3_12389 | `transformers` 版本不兼容 |
| am_7B_auto_r0p3_12468 | CUDA OOM (单卡80G不够) |
| am_7B_auto_r0p3_12546/12552/12557 | `ValueError: Unsupported fixed mode: auto` |
| am_7B_auto_r0p6_* | 同上 |

**原因**: `run_autoroute_audiomarathon.py` 的 `get_fixed_weights_path()` 函数不支持 `auto` mode 在 7B 模型上运行。需要以下修改：
1. 7B 模型使用 `uniform_head_weights_layer1_7B.json` 而非 3B 的 uniform weights
2. `get_fixed_weights_path` 需要为 7B 添加正确的路径映射
3. 内存可能需要 2×A100（7B模型 ~30GB + 推理缓存）

---

## 三、数据完备性

| 实验 | 状态 |
|------|------|
| 7B MMAU-Pro (auto_route, r=0.3/0.6/0.9) | ✅ 完成 |
| 7B MMAU-Pro (DART, r=0.3/0.6/0.9) | ✅ 完成 |
| 7B MMAU-Pro (soft_route, r=0.3/0.6/0.9) | ✅ 完成 (NEW) |
| 7B AudioMarathon (all methods) | ❌ 全部失败 |

---

## 四、数据来源

- 7B auto_route: `logs/7B_calibration/mmau_7B_auto_r0p3_12558.out` 等
- 7B DART: `logs/dart_mmaupro/dart_mmau_7B_r0p3_12356.out` 等
- 7B soft_route: `logs/7B_softrouter_calibration/mmau_7B_sr_r0p3_13284.out` 等
