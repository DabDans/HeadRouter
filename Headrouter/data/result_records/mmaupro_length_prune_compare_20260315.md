# MMAU-Pro 按长度分层的 Token Prune 对比（2026-03-15）

> 注意：本文件使用历史 `fastv(rope)` 旧口径。最新合并重排版本请优先使用：`/mnt/users/hepeize-20251016/result_record/mmaupro_length_prune_compare_merged_20260315.md`。

数据源：`/mnt/users/hepeize-20251016/MMAUPro/parquets/*.json`（`summary/results.correct`）

长度归一化：`ultra_long` 合并到 `ultra-long`，`None` 记为 `unknown`。

方法：auto(no-rope), soft_route(no-rope), fastv(rope), frame(rope), fastv(no-rope), auto_r02(no-rope)。

## length_type = short

| ratio | auto(no-rope) | soft_route(no-rope) | fastv(rope) | frame(rope) | fastv(no-rope) | auto_r02(no-rope) |
|---|---:|---:|---:|---:|---:|---:|
| 0.3 | 0.5710 | 0.5673 | 0.5757 | 0.5747 | 0.5701 | 0.5794 |
| 0.6 | 0.5571 | 0.5580 | 0.5757 | 0.5822 | 0.5627 | 0.5552 |
| 0.9 | 0.5144 | 0.5125 | 0.5757 | 0.5506 | 0.5274 | 0.5274 |

## length_type = medium

| ratio | auto(no-rope) | soft_route(no-rope) | fastv(rope) | frame(rope) | fastv(no-rope) | auto_r02(no-rope) |
|---|---:|---:|---:|---:|---:|---:|
| 0.3 | 0.6429 | 0.6419 | 0.6419 | 0.6419 | 0.6448 | 0.6457 |
| 0.6 | 0.6314 | 0.6276 | 0.6419 | 0.6248 | 0.6267 | 0.6276 |
| 0.9 | 0.5867 | 0.5867 | 0.6419 | 0.5876 | 0.5714 | 0.5771 |

## length_type = long

| ratio | auto(no-rope) | soft_route(no-rope) | fastv(rope) | frame(rope) | fastv(no-rope) | auto_r02(no-rope) |
|---|---:|---:|---:|---:|---:|---:|
| 0.3 | 0.6507 | 0.6472 | 0.6454 | 0.6489 | 0.6454 | 0.6489 |
| 0.6 | 0.6401 | 0.6489 | 0.6454 | 0.6330 | 0.6348 | 0.6436 |
| 0.9 | 0.6241 | 0.6223 | 0.6454 | 0.5940 | 0.6223 | 0.6294 |

## length_type = ultra-long

| ratio | auto(no-rope) | soft_route(no-rope) | fastv(rope) | frame(rope) | fastv(no-rope) | auto_r02(no-rope) |
|---|---:|---:|---:|---:|---:|---:|
| 0.3 | 0.5930 | 0.5988 | 0.5872 | 0.5930 | 0.5988 | 0.5814 |
| 0.6 | 0.5814 | 0.5930 | 0.5872 | 0.5930 | 0.5814 | 0.5930 |
| 0.9 | 0.5174 | 0.5349 | 0.5872 | 0.6221 | 0.5116 | 0.5233 |

## length_type = unknown

| ratio | auto(no-rope) | soft_route(no-rope) | fastv(rope) | frame(rope) | fastv(no-rope) | auto_r02(no-rope) |
|---|---:|---:|---:|---:|---:|---:|
| 0.3 | 0.3494 | 0.3418 | 0.3443 | 0.3494 | 0.3443 | 0.3418 |
| 0.6 | 0.3620 | 0.3722 | 0.3443 | 0.3443 | 0.3367 | 0.3392 |
| 0.9 | 0.3443 | 0.3266 | 0.3443 | 0.2861 | 0.3367 | 0.3367 |

## 关键观察（按长度）

- short, r=0.3: 最优 `auto_r02(no-rope)` = 0.5794 (624/1077)
- short, r=0.6: 最优 `frame(rope)` = 0.5822 (627/1077)
- short, r=0.9: 最优 `fastv(rope)` = 0.5757 (620/1077)
- medium, r=0.3: 最优 `auto_r02(no-rope)` = 0.6457 (678/1050)
- medium, r=0.6: 最优 `fastv(rope)` = 0.6419 (674/1050)
- medium, r=0.9: 最优 `fastv(rope)` = 0.6419 (674/1050)
- long, r=0.3: 最优 `auto(no-rope)` = 0.6507 (367/564)
- long, r=0.6: 最优 `soft_route(no-rope)` = 0.6489 (366/564)
- long, r=0.9: 最优 `fastv(rope)` = 0.6454 (364/564)
- ultra-long, r=0.3: 最优 `soft_route(no-rope)` = 0.5988 (103/172)
- ultra-long, r=0.6: 最优 `auto_r02(no-rope)` = 0.5930 (102/172)
- ultra-long, r=0.9: 最优 `frame(rope)` = 0.6221 (107/172)
- unknown, r=0.3: 最优 `auto(no-rope)` = 0.3494 (138/395)
- unknown, r=0.6: 最优 `soft_route(no-rope)` = 0.3722 (147/395)
- unknown, r=0.9: 最优 `auto(no-rope)` = 0.3443 (136/395)
