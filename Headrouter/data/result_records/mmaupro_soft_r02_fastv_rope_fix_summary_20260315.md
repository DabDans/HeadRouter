# MMAU-Pro 新增结果汇总（soft_route_r02 + fastv_rope_fix）

时间：2026-03-15

数据来源：
- `/mnt/users/hepeize-20251016/MMAUPro/parquets/soft_router_r02_no_rope_soft_route_L2_r0p{3,6,9}.json`
- `/mnt/users/hepeize-20251016/MMAUPro/parquets/fastv_rope_fix_fastv_L2_r0p{3,6,9}.json`

## 1) 新结果（summary.mcq_exact_match）

| ratio | soft_route_r02(no-rope) | fastv_rope_fix |
|---|---:|---:|
| 0.3 | 0.5841 | 0.5301 |
| 0.6 | 0.5715 | 0.5206 |
| 0.9 | 0.5353 | 0.4920 |

对应样本计数（3 个 ratio 均一致）：
- processed/requested = 3430/5305
- mappable MCQ = 3258

## 2) 相对旧结果的变化（new - old）

旧结果基线：
- soft old: `soft_router_no_rope_soft_route_*`
- fastv old: `fastv_rope_fastv_*`

| ratio | soft_route_r02 delta | fastv_rope_fix delta |
|---|---:|---:|
| 0.3 | +0.0046 | -0.0515 |
| 0.6 | -0.0040 | -0.0610 |
| 0.9 | +0.0012 | -0.0896 |

## 3) 观察

- `soft_route_r02` 与旧 `soft_route` 基本持平（波动在约 ±0.005 量级）。
- `fastv_rope_fix` 明显低于旧 `fastv_rope`，且随 ratio 增大继续下降（0.5301 -> 0.5206 -> 0.4920）。
- 这说明之前 `fastv(rope)` 的“几乎恒定高分”确实异常；修复后已恢复为会随 pruning ratio 变化的行为。
