# MMAU-Pro 四方法结果汇总（fewshot / frame+rope / DART / fastv-fix）

## 口径说明

- 方法集合：
  - fewshot_frame_soft_route_no_rope
  - frame_rope
  - dart（相似度 token pruning，来自 run_dart_mmaupro.py）
  - fastv_rope_fix
- ratio：0.3 / 0.6 / 0.9
- 提供两种口径：
  - 官方总分：summary.mcq_exact_match（全量题）
  - 保留任务加权分：去掉 sound_music_speech / music_speech / sound_speech / multi 后，仅在 speech+acoustic 上按样本数加权
- 保留任务加权分的样本权重：speech_n=751，acoustic_n=1816（总计 2567）

## 1) 官方总分（全量题）

| Method | r=0.3 | r=0.6 | r=0.9 | Avg |
|---|---:|---:|---:|---:|
| fewshot_frame_soft_route_no_rope | 0.5823 | 0.5792 | 0.5516 | 0.5710 |
| frame_rope | 0.5829 | 0.5764 | 0.5417 | 0.5670 |
| dart | 0.5703 | 0.5516 | 0.5374 | 0.5531 |
| fastv_rope_fix | 0.5301 | 0.5206 | 0.4920 | 0.5142 |

### 官方总分排名（按 Avg）

1. fewshot_frame_soft_route_no_rope (0.5710)
2. frame_rope (0.5670)
3. dart (0.5531)
4. fastv_rope_fix (0.5142)

## 2) 保留任务加权分（speech+acoustic）

| Method | r=0.3 | r=0.6 | r=0.9 | Avg |
|---|---:|---:|---:|---:|
| fewshot_frame_soft_route_no_rope | 0.5769 | 0.5695 | 0.5364 | 0.5610 |
| frame_rope | 0.5734 | 0.5672 | 0.5263 | 0.5556 |
| dart | 0.5606 | 0.5392 | 0.5224 | 0.5407 |
| fastv_rope_fix | 0.5173 | 0.5072 | 0.4733 | 0.4993 |

### 保留任务加权分排名（按 Avg）

1. fewshot_frame_soft_route_no_rope (0.5610)
2. frame_rope (0.5556)
3. dart (0.5407)
4. fastv_rope_fix (0.4993)

## 3) 保留任务分项小分（r=0.3）

| Category | fewshot_frame_soft_route_no_rope | frame_rope | dart | fastv_rope_fix |
|---|---:|---:|---:|---:|
| speech | 329/568 = 0.5792 | 328/568 = 0.5775 | 316/568 = 0.5563 | 298/568 = 0.5246 |
| voice_chat | 100/183 = 0.5464 | 100/183 = 0.5464 | 92/183 = 0.5027 | 86/183 = 0.4699 |
| sound | 336/656 = 0.5122 | 332/656 = 0.5061 | 325/656 = 0.4954 | 278/656 = 0.4238 |
| music | 610/935 = 0.6524 | 607/935 = 0.6492 | 602/935 = 0.6439 | 548/935 = 0.5861 |
| spatial_audio | 90/200 = 0.4500 | 89/200 = 0.4450 | 88/200 = 0.4400 | 102/200 = 0.5100 |
| sound_music | 16/25 = 0.6400 | 16/25 = 0.6400 | 16/25 = 0.6400 | 16/25 = 0.6400 |

## 4) 保留任务分项小分（r=0.6）

| Category | fewshot_frame_soft_route_no_rope | frame_rope | dart | fastv_rope_fix |
|---|---:|---:|---:|---:|
| speech | 322/568 = 0.5669 | 309/568 = 0.5440 | 274/568 = 0.4824 | 283/568 = 0.4982 |
| voice_chat | 97/183 = 0.5301 | 95/183 = 0.5191 | 89/183 = 0.4863 | 85/183 = 0.4645 |
| sound | 342/656 = 0.5213 | 348/656 = 0.5305 | 329/656 = 0.5015 | 271/656 = 0.4131 |
| music | 595/935 = 0.6364 | 594/935 = 0.6353 | 593/935 = 0.6342 | 544/935 = 0.5818 |
| spatial_audio | 90/200 = 0.4500 | 95/200 = 0.4750 | 84/200 = 0.4200 | 103/200 = 0.5150 |
| sound_music | 16/25 = 0.6400 | 15/25 = 0.6000 | 15/25 = 0.6000 | 16/25 = 0.6400 |

## 5) 保留任务分项小分（r=0.9）

| Category | fewshot_frame_soft_route_no_rope | frame_rope | dart | fastv_rope_fix |
|---|---:|---:|---:|---:|
| speech | 264/568 = 0.4648 | 240/568 = 0.4225 | 233/568 = 0.4102 | 237/568 = 0.4173 |
| voice_chat | 81/183 = 0.4426 | 75/183 = 0.4098 | 76/183 = 0.4153 | 81/183 = 0.4426 |
| sound | 361/656 = 0.5503 | 356/656 = 0.5427 | 351/656 = 0.5351 | 259/656 = 0.3948 |
| music | 566/935 = 0.6053 | 571/935 = 0.6107 | 577/935 = 0.6171 | 517/935 = 0.5529 |
| spatial_audio | 91/200 = 0.4550 | 96/200 = 0.4800 | 91/200 = 0.4550 | 104/200 = 0.5200 |
| sound_music | 14/25 = 0.5600 | 13/25 = 0.5200 | 13/25 = 0.5200 | 17/25 = 0.6800 |

## 6) Baseline 分项小分（frame_rope_r0，不裁剪）

| Category | frame_rope_r0 (baseline) |
|---|---:|
| speech | 335/568 = 0.5898 |
| voice_chat | 99/183 = 0.5410 |
| sound | 332/656 = 0.5061 |
| music | 612/935 = 0.6545 |
| spatial_audio | 92/200 = 0.4600 |
| sound_music | 16/25 = 0.6400 |

## 7) 关键结论

- fewshot_frame_soft_route_no_rope 在两种口径下的平均分都为四者第一。
- frame_rope 稳定排第二，尤其在 r=0.9 下明显强于 dart 与 fastv_rope_fix。
- dart（相似度 token pruning）在 r=0.3 与 r=0.9 均高于 fastv_rope_fix，但显著低于 fewshot 与 frame_rope。
- fastv_rope_fix 在两种口径下都显著落后于前三方法。

## 8) 数据来源

- MMAUPro/parquets/fewshot_frame_soft_router_no_rope_frame_soft_route_L2_r0p3.json
- MMAUPro/parquets/fewshot_frame_soft_router_no_rope_frame_soft_route_L2_r0p6.json
- MMAUPro/parquets/fewshot_frame_soft_router_no_rope_frame_soft_route_L2_r0p9.json
- MMAUPro/parquets/frame_rope_frame_L2_r0p3.json
- MMAUPro/parquets/frame_rope_frame_L2_r0p6.json
- MMAUPro/parquets/frame_rope_frame_L2_r0p9.json
- Other_codes/src/Qwen_2.5_Omni/HAWK_exp/run_dart_mmaupro.py
- Other_codes/src/Qwen_2.5_Omni/HAWK_exp/DART_MMAUPro_Results/3B/ratio_0.3/dart_3B_r0p3_L2.json
- Other_codes/src/Qwen_2.5_Omni/HAWK_exp/DART_MMAUPro_Results/3B/ratio_0.6/dart_3B_r0p6_L2.json
- Other_codes/src/Qwen_2.5_Omni/HAWK_exp/DART_MMAUPro_Results/3B/ratio_0.9/dart_3B_r0p9_L2.json
- MMAUPro/parquets/fastv_rope_fix_fastv_L2_r0p3.json
- MMAUPro/parquets/fastv_rope_fix_fastv_L2_r0p6.json
- MMAUPro/parquets/fastv_rope_fix_fastv_L2_r0p9.json
- MMAUPro/parquets/frame_rope_r0_frame_L2_r0p0.json
