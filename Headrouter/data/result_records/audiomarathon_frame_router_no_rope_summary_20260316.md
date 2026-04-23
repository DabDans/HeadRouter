# AudioMarathon: frame_auto vs frame_soft_route (no rope + frame)

数据来源：`src/Qwen_2.5_Omni/HAWK_exp/AutoRoute_FrameRouter_NoRope_20260315_222524`（6 个作业，全部 COMPLETED 0:0）。

## 1) 总结论

- 全部 30 组任务对比：frame_soft_route 胜 **16**，frame_auto 胜 **8**，平 **6**。
- r=0.3: frame_soft_route 5 胜 / frame_auto 2 胜 / 平 3。
- r=0.6: frame_soft_route 6 胜 / frame_auto 2 胜 / 平 2。
- r=0.9: frame_soft_route 5 胜 / frame_auto 4 胜 / 平 1。

## 2) 分类任务宏平均（不含 LibriSpeech WER）

| ratio | frame_auto | frame_soft_route | delta(soft-auto) |
|---|---:|---:|---:|
| 0.3 | 0.6127 | 0.6137 | +0.0011 |
| 0.6 | 0.6100 | 0.6100 | +0.0001 |
| 0.9 | 0.5684 | 0.5730 | +0.0047 |

## 3) 各任务明细

| ratio | task | metric | frame_auto | frame_soft_route | delta(soft-auto) | winner |
|---|---|---|---:|---:|---:|---|
| 0.3 | desed | accuracy | 0.7283 | 0.7362 | +0.0079 | frame_soft_route |
| 0.3 | gtzan | accuracy | 1.0000 | 1.0000 | +0.0000 | tie |
| 0.3 | had | f1_macro | 0.3333 | 0.3333 | +0.0000 | tie |
| 0.3 | librispeech | wer | 4.0700 | 3.1700 | -0.9000 | frame_soft_route |
| 0.3 | race | accuracy | 0.8268 | 0.8293 | +0.0025 | frame_soft_route |
| 0.3 | slue | accuracy | 0.2939 | 0.2878 | -0.0061 | frame_auto |
| 0.3 | tau | accuracy | 0.6865 | 0.6943 | +0.0078 | frame_soft_route |
| 0.3 | vesus | accuracy | 0.3483 | 0.3427 | -0.0056 | frame_auto |
| 0.3 | voxceleb_age | accuracy | 0.3030 | 0.3062 | +0.0032 | frame_soft_route |
| 0.3 | voxceleb_gender | accuracy | 0.9939 | 0.9939 | +0.0000 | tie |
| 0.6 | desed | accuracy | 0.7362 | 0.7402 | +0.0040 | frame_soft_route |
| 0.6 | gtzan | accuracy | 1.0000 | 1.0000 | +0.0000 | tie |
| 0.6 | had | f1_macro | 0.3333 | 0.3333 | +0.0000 | tie |
| 0.6 | librispeech | wer | 11.1500 | 10.5000 | -0.6500 | frame_soft_route |
| 0.6 | race | accuracy | 0.7951 | 0.7976 | +0.0025 | frame_soft_route |
| 0.6 | slue | accuracy | 0.3163 | 0.3143 | -0.0020 | frame_auto |
| 0.6 | tau | accuracy | 0.6917 | 0.6952 | +0.0035 | frame_soft_route |
| 0.6 | vesus | accuracy | 0.3315 | 0.3202 | -0.0113 | frame_auto |
| 0.6 | voxceleb_age | accuracy | 0.2947 | 0.2978 | +0.0031 | frame_soft_route |
| 0.6 | voxceleb_gender | accuracy | 0.9908 | 0.9918 | +0.0010 | frame_soft_route |
| 0.9 | desed | accuracy | 0.6535 | 0.6772 | +0.0237 | frame_soft_route |
| 0.9 | gtzan | accuracy | 0.9917 | 0.9917 | +0.0000 | tie |
| 0.9 | had | f1_macro | 0.3369 | 0.3333 | -0.0036 | frame_auto |
| 0.9 | librispeech | wer | 90.9700 | 94.6300 | +3.6600 | frame_auto |
| 0.9 | race | accuracy | 0.6293 | 0.6305 | +0.0012 | frame_soft_route |
| 0.9 | slue | accuracy | 0.2796 | 0.2918 | +0.0122 | frame_soft_route |
| 0.9 | tau | accuracy | 0.6245 | 0.6323 | +0.0078 | frame_soft_route |
| 0.9 | vesus | accuracy | 0.3596 | 0.3427 | -0.0169 | frame_auto |
| 0.9 | voxceleb_age | accuracy | 0.2936 | 0.2926 | -0.0010 | frame_auto |
| 0.9 | voxceleb_gender | accuracy | 0.9467 | 0.9652 | +0.0185 | frame_soft_route |

## 4) 文件

- 明细 CSV: `result_record/audiomarathon_frame_router_no_rope_per_task_20260316.csv`
- 本文档: `result_record/audiomarathon_frame_router_no_rope_summary_20260316.md`
