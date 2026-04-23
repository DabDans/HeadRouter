# MMAU-Pro 保留任务对比（三方法，r=0.3/0.6/0.9）

## 口径说明

- 方法：
  - fewshot_frame_soft_route_no_rope
  - frame_rope
  - fastv_rope_fix
- 已去掉类别：
  - sound_music_speech
  - music_speech
  - sound_speech
  - multi
- 保留类别：
  - speech
  - voice_chat
  - sound
  - music
  - spatial_audio
  - sound_music
- 统计口径：
  - 仅统计 `gt_letter` 非空样本。
  - `speech_acc` = (speech + voice_chat) / 其样本总数。
  - `acoustic_acc` = (sound + music + spatial_audio + sound_music) / 其样本总数。
  - `weighted_score` = (speech_correct + acoustic_correct) / (speech_n + acoustic_n)。

## 1) 总览（加权分）

| Ratio | Method | weighted_score | speech_acc | acoustic_acc | speech_n | acoustic_n |
|---|---|---:|---:|---:|---:|---:|
| 0.3 | fewshot_frame_soft_route_no_rope | 0.5769 | 0.5712 | 0.5793 | 751 | 1816 |
| 0.3 | frame_rope | 0.5734 | 0.5699 | 0.5749 | 751 | 1816 |
| 0.3 | fastv_rope_fix | 0.5173 | 0.5113 | 0.5198 | 751 | 1816 |
| 0.6 | fewshot_frame_soft_route_no_rope | 0.5695 | 0.5579 | 0.5743 | 751 | 1816 |
| 0.6 | frame_rope | 0.5672 | 0.5379 | 0.5793 | 751 | 1816 |
| 0.6 | fastv_rope_fix | 0.5072 | 0.4900 | 0.5143 | 751 | 1816 |
| 0.9 | fewshot_frame_soft_route_no_rope | 0.5364 | 0.4594 | 0.5683 | 751 | 1816 |
| 0.9 | frame_rope | 0.5263 | 0.4194 | 0.5705 | 751 | 1816 |
| 0.9 | fastv_rope_fix | 0.4733 | 0.4234 | 0.4939 | 751 | 1816 |

## 2) 保留类别明细（r=0.3）

| Category | fewshot_frame_soft_route_no_rope | frame_rope | fastv_rope_fix |
|---|---:|---:|---:|
| speech | 329/568 = 0.5792 | 328/568 = 0.5775 | 298/568 = 0.5246 |
| voice_chat | 100/183 = 0.5464 | 100/183 = 0.5464 | 86/183 = 0.4699 |
| sound | 336/656 = 0.5122 | 332/656 = 0.5061 | 278/656 = 0.4238 |
| music | 610/935 = 0.6524 | 607/935 = 0.6492 | 548/935 = 0.5861 |
| spatial_audio | 90/200 = 0.4500 | 89/200 = 0.4450 | 102/200 = 0.5100 |
| sound_music | 16/25 = 0.6400 | 16/25 = 0.6400 | 16/25 = 0.6400 |

## 3) 保留类别明细（r=0.6）

| Category | fewshot_frame_soft_route_no_rope | frame_rope | fastv_rope_fix |
|---|---:|---:|---:|
| speech | 322/568 = 0.5669 | 309/568 = 0.5440 | 283/568 = 0.4982 |
| voice_chat | 97/183 = 0.5301 | 95/183 = 0.5191 | 85/183 = 0.4645 |
| sound | 342/656 = 0.5213 | 348/656 = 0.5305 | 271/656 = 0.4131 |
| music | 595/935 = 0.6364 | 594/935 = 0.6353 | 544/935 = 0.5818 |
| spatial_audio | 90/200 = 0.4500 | 95/200 = 0.4750 | 103/200 = 0.5150 |
| sound_music | 16/25 = 0.6400 | 15/25 = 0.6000 | 16/25 = 0.6400 |

## 4) 保留类别明细（r=0.9）

| Category | fewshot_frame_soft_route_no_rope | frame_rope | fastv_rope_fix |
|---|---:|---:|---:|
| speech | 264/568 = 0.4648 | 240/568 = 0.4225 | 237/568 = 0.4173 |
| voice_chat | 81/183 = 0.4426 | 75/183 = 0.4098 | 81/183 = 0.4426 |
| sound | 361/656 = 0.5503 | 356/656 = 0.5427 | 259/656 = 0.3948 |
| music | 566/935 = 0.6053 | 571/935 = 0.6107 | 517/935 = 0.5529 |
| spatial_audio | 91/200 = 0.4550 | 96/200 = 0.4800 | 104/200 = 0.5200 |
| sound_music | 14/25 = 0.5600 | 13/25 = 0.5200 | 17/25 = 0.6800 |

## 5) 简要结论

- 在保留任务口径下，fewshot_frame_soft_route_no_rope 在三个 ratio 的 weighted_score 都高于 frame_rope。
- fastv_rope_fix 在该口径下明显低于前两者。
- frame_rope 在 acoustic 子任务上较稳定，但 speech 子任务在 r=0.9 下降更明显。
