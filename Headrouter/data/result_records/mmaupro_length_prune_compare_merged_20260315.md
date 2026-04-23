# MMAU-Pro 按长度分层对比（合并重排口径，2026-03-15）

数据源：`/mnt/users/hepeize-20251016/MMAUPro/parquets/*.json`（`results.correct` + dataset parquet 的 `id->length_type` 映射）。

口径说明：
- 已纳入 `auto_r02` 与 `soft_route_r02`。
- `fastv(rope)` 使用修复后 `fastv_rope_fix`。
- 仅统计 `correct is not None` 的 3258 条可映射 MCQ 样本。

## length_type = short

| ratio | auto(no-rope) | auto_r02(no-rope) | soft_route(no-rope) | soft_route_r02(no-rope) | frame(rope) | fastv(no-rope) | fastv_rope_fix |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 0.5710 | 0.5794 | 0.5673 | 0.5775 | 0.5747 | 0.5701 | 0.5237 |
| 0.6 | 0.5571 | 0.5552 | 0.5580 | 0.5562 | 0.5822 | 0.5627 | 0.5097 |
| 0.9 | 0.5144 | 0.5274 | 0.5125 | 0.5237 | 0.5506 | 0.5274 | 0.4717 |

## length_type = medium

| ratio | auto(no-rope) | auto_r02(no-rope) | soft_route(no-rope) | soft_route_r02(no-rope) | frame(rope) | fastv(no-rope) | fastv_rope_fix |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 0.6429 | 0.6457 | 0.6419 | 0.6457 | 0.6419 | 0.6448 | 0.6152 |
| 0.6 | 0.6314 | 0.6276 | 0.6276 | 0.6305 | 0.6248 | 0.6267 | 0.6086 |
| 0.9 | 0.5867 | 0.5771 | 0.5867 | 0.5743 | 0.5876 | 0.5714 | 0.5714 |

## length_type = long

| ratio | auto(no-rope) | auto_r02(no-rope) | soft_route(no-rope) | soft_route_r02(no-rope) | frame(rope) | fastv(no-rope) | fastv_rope_fix |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 0.6507 | 0.6489 | 0.6472 | 0.6507 | 0.6489 | 0.6454 | 0.5585 |
| 0.6 | 0.6401 | 0.6436 | 0.6489 | 0.6454 | 0.6330 | 0.6348 | 0.5408 |
| 0.9 | 0.6241 | 0.6294 | 0.6223 | 0.6241 | 0.5940 | 0.6223 | 0.5213 |

## length_type = ultra-long

| ratio | auto(no-rope) | auto_r02(no-rope) | soft_route(no-rope) | soft_route_r02(no-rope) | frame(rope) | fastv(no-rope) | fastv_rope_fix |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 0.5930 | 0.5814 | 0.5988 | 0.5872 | 0.5930 | 0.5988 | 0.5349 |
| 0.6 | 0.5814 | 0.5930 | 0.5930 | 0.5872 | 0.5930 | 0.5814 | 0.5465 |
| 0.9 | 0.5174 | 0.5233 | 0.5349 | 0.5116 | 0.6221 | 0.5116 | 0.5465 |

## length_type = unknown

| ratio | auto(no-rope) | auto_r02(no-rope) | soft_route(no-rope) | soft_route_r02(no-rope) | frame(rope) | fastv(no-rope) | fastv_rope_fix |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 0.3494 | 0.3418 | 0.3418 | 0.3418 | 0.3494 | 0.3443 | 0.2785 |
| 0.6 | 0.3620 | 0.3392 | 0.3722 | 0.3443 | 0.3443 | 0.3367 | 0.2759 |
| 0.9 | 0.3443 | 0.3367 | 0.3266 | 0.3468 | 0.2861 | 0.3367 | 0.2709 |

## 关键观察（每个 length_type + ratio 的最优方法）

- short, r=0.3: 最优 `auto_r02(no-rope)` = 0.5794 (624/1077)
- short, r=0.6: 最优 `frame(rope)` = 0.5822 (627/1077)
- short, r=0.9: 最优 `frame(rope)` = 0.5506 (593/1077)
- medium, r=0.3: 最优 `auto_r02(no-rope)` = 0.6457 (678/1050)
- medium, r=0.6: 最优 `auto(no-rope)` = 0.6314 (663/1050)
- medium, r=0.9: 最优 `frame(rope)` = 0.5876 (617/1050)
- long, r=0.3: 最优 `auto(no-rope)` = 0.6507 (367/564)
- long, r=0.6: 最优 `soft_route(no-rope)` = 0.6489 (366/564)
- long, r=0.9: 最优 `auto_r02(no-rope)` = 0.6294 (355/564)
- ultra-long, r=0.3: 最优 `soft_route(no-rope)` = 0.5988 (103/172)
- ultra-long, r=0.6: 最优 `auto_r02(no-rope)` = 0.5930 (102/172)
- ultra-long, r=0.9: 最优 `frame(rope)` = 0.6221 (107/172)
- unknown, r=0.3: 最优 `auto(no-rope)` = 0.3494 (138/395)
- unknown, r=0.6: 最优 `soft_route(no-rope)` = 0.3722 (147/395)
- unknown, r=0.9: 最优 `soft_route_r02(no-rope)` = 0.3468 (137/395)
