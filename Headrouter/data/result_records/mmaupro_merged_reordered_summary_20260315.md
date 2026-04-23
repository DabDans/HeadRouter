# MMAU-Pro 合并后重排结论（2026-03-15）

数据来源：`/mnt/users/hepeize-20251016/MMAUPro/parquets/*.json` 的 `summary.mcq_exact_match`。

口径说明：
- 已合并主矩阵 + `auto_r02` + `soft_route_r02` + `fastv_rope_fix` + `frame_soft_route` + `frame_auto` + `frame_soft_route_v2`。
- `fastv(rope)` 采用修复后结果 `fastv_rope_fix_*`，不再使用旧 `fastv_rope_*` 作为主结论。

## 1) 合并总表（主结论口径）

| method | r=0.3 | r=0.6 | r=0.9 | avg(0.3/0.6/0.9) |
|---|---:|---:|---:|---:|
| frame_soft_route_no_rope_v2 | 0.5795 | 0.5829 | 0.5537 | 0.5720 |
| frame_soft_route_no_rope | 0.5795 | 0.5829 | 0.5522 | 0.5715 |
| frame_auto_no_rope | 0.5823 | 0.5786 | 0.5497 | 0.5702 |
| frame_rope | 0.5829 | 0.5764 | 0.5417 | 0.5670 |
| auto_no_rope | 0.5823 | 0.5731 | 0.5362 | 0.5639 |
| auto_r02_no_rope | 0.5841 | 0.5697 | 0.5378 | 0.5639 |
| soft_route_r02_no_rope | 0.5841 | 0.5715 | 0.5353 | 0.5636 |
| soft_route_no_rope | 0.5795 | 0.5755 | 0.5341 | 0.5630 |
| fastv_no_rope | 0.5813 | 0.5694 | 0.5341 | 0.5616 |
| fastv_rope_fix | 0.5301 | 0.5206 | 0.4920 | 0.5142 |

## 2) 逐 ratio 最优（重排后优先结论）

- r=0.3: `auto_r02_no_rope` 与 `soft_route_r02_no_rope` 并列第一（0.5841）。
- r=0.6: `frame_soft_route_no_rope_v2` 与 `frame_soft_route_no_rope` 并列第一（0.5829）。
- r=0.9: `frame_soft_route_no_rope_v2` 第一（0.5537）。

## 3) 最终排行榜（按 avg）

1. `frame_soft_route_no_rope_v2` = **0.5720**
2. `frame_soft_route_no_rope` = **0.5715**
3. `frame_auto_no_rope` = **0.5702**
4. `frame_rope` = **0.5670**
5. `auto_no_rope` = **0.5639**
6. `auto_r02_no_rope` = **0.5639**
7. `soft_route_r02_no_rope` = **0.5636**
8. `soft_route_no_rope` = **0.5630**
9. `fastv_no_rope` = **0.5616**
10. `fastv_rope_fix` = **0.5142**

## 4) 关键增益（frame + soft route 组合）

- `frame_soft_route_no_rope_v2` 相对 `frame_soft_route_no_rope`：
  - r=0.3: +0.0000
  - r=0.6: +0.0000
  - r=0.9: +0.0015
  - avg: +0.0005
- `frame_auto_no_rope` 相对 `auto_no_rope`：
  - r=0.3: +0.0000
  - r=0.6: +0.0055
  - r=0.9: +0.0135
  - avg: +0.0063
- 结论：frame 与 router 的组合在中高压缩比（0.6/0.9）持续受益，且 `frame_soft_route_no_rope_v2` 是当前综合最优。

## 5) 关于 fastv(rope) 的最终解释

- 修复后 `fastv_rope_fix` 明显低于旧 `fastv_rope`，且随 ratio 增大下降（0.5301 -> 0.5206 -> 0.4920）。
- 旧版本 `fastv_rope` 的“高且几乎不随 ratio 变化”现象属于异常行为，不应继续作为主比较结论。

## 6) 可执行结论（按优先级）

1. 默认主跑法：`frame_soft_route_no_rope_v2`（当前合并口径综合第一）。
2. 若强调低压缩（r=0.3）单点最优：可选 `auto_r02_no_rope` 或 `soft_route_r02_no_rope`。
3. 若希望 frame+router 但更偏离散路由：可选 `frame_auto_no_rope`（综合第二梯队，0.9 明显优于纯 auto）。
4. 若追求稳健 rope 基线：`frame_rope` 仍是强基线，但综合已被新组合超过。
4. `fastv_rope_fix` 仅建议作为修复后行为参考，不建议作为当前最优方案。
