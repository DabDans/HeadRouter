# MMAU-Pro Parquets 指标汇总（2026-03-15）

> 注意：本文件包含历史 `fastv(rope)` 旧口径。最新合并重排口径请优先使用：`/mnt/users/hepeize-20251016/result_record/mmaupro_merged_reordered_summary_20260315.md`。

数据来源：`/mnt/users/hepeize-20251016/MMAUPro/parquets/*.json` 中 `summary.mcq_exact_match`

## 1) 基线 5 方法（你提供的表）

| ratio | auto(no-rope) | soft_route(no-rope) | fastv(rope) | frame(rope) | fastv(no-rope) |
|---|---:|---:|---:|---:|---:|
| 0.3 | 0.5823 | 0.5795 | 0.5816 | 0.5829 | 0.5813 |
| 0.6 | 0.5731 | 0.5755 | 0.5816 | 0.5764 | 0.5694 |
| 0.9 | 0.5362 | 0.5341 | 0.5816 | 0.5417 | 0.5341 |

结论（基线 5 方法）：
- r=0.3 最好是 frame(rope)：0.5829
- r=0.6 最好是 fastv(rope)：0.5816
- r=0.9 最好是 fastv(rope)：0.5816
- auto/soft/no-rope-fastv 在高压缩比（0.9）下降明显，fastv(rope)最稳

## 2) 新增：2% 校准 auto-router（r02）

新结果文件：
- `autorouter_r02_no_rope_auto_L2_r0p3.json`
- `autorouter_r02_no_rope_auto_L2_r0p6.json`
- `autorouter_r02_no_rope_auto_L2_r0p9.json`

| ratio | auto(no-rope) | auto_r02(no-rope) | delta(r02-old) |
|---|---:|---:|---:|
| 0.3 | 0.5823 | 0.5841 | +0.0018 |
| 0.6 | 0.5731 | 0.5697 | -0.0034 |
| 0.9 | 0.5362 | 0.5378 | +0.0016 |

补充观察：
- 2% 校准后总体变化很小，和原 auto(no-rope) 基本持平
- 在 r=0.3 与 r=0.9 略有提升，r=0.6 略有下降

## 3) 当前“含 r02”横向对比（参考）

| ratio | auto(no-rope) | soft_route(no-rope) | fastv(rope) | frame(rope) | fastv(no-rope) | auto_r02(no-rope) |
|---|---:|---:|---:|---:|---:|---:|
| 0.3 | 0.5823 | 0.5795 | 0.5816 | 0.5829 | 0.5813 | 0.5841 |
| 0.6 | 0.5731 | 0.5755 | 0.5816 | 0.5764 | 0.5694 | 0.5697 |
| 0.9 | 0.5362 | 0.5341 | 0.5816 | 0.5417 | 0.5341 | 0.5378 |
