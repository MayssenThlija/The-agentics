# Recorded demonstrations (SO-101, LeRobot)

The 20 teleoperated episodes the grasp policies (ACT, SmolVLA, pi0.5) are trained on.
One clip per episode, both cameras side by side: **front** on the left, **wrist** on the right.

- Original: LeRobot v3 dataset, 30 fps, 640x480 AV1 per camera, ~270 MB
- Here: H.264, 480x360 per camera, ~7 MB total (just to watch; the training data itself is unchanged)
- Camera names match the dataset features `observation.images.front` / `observation.images.wrist`
  (same names as in `perception/commander_config.json`)
- Task texts are exactly what the language policies (SmolVLA, pi0.5) were trained with. Use them
  verbatim as `task` in `commander_config.json`: `grasp the orange box`, `grasp the black box`

| episode | task | frames | seconds |
|---|---|---|---|
| [00](episode_00_black_box.mp4) | grasp the black box | 488 | 16.3 |
| [01](episode_01_orange_box.mp4) | grasp the orange box | 318 | 10.6 |
| [02](episode_02_orange_box.mp4) | grasp the orange box | 653 | 21.8 |
| [03](episode_03_orange_box.mp4) | grasp the orange box | 895 | 29.8 |
| [04](episode_04_orange_box.mp4) | grasp the orange box | 377 | 12.6 |
| [05](episode_05_orange_box.mp4) | grasp the orange box | 320 | 10.7 |
| [06](episode_06_orange_box.mp4) | grasp the orange box | 478 | 15.9 |
| [07](episode_07_black_box.mp4) | grasp the black box | 110 | 3.7 |
| [08](episode_08_black_box.mp4) | grasp the black box | 405 | 13.5 |
| [09](episode_09_black_box.mp4) | grasp the black box | 222 | 7.4 |
| [10](episode_10_black_box.mp4) | grasp the black box | 367 | 12.2 |
| [11](episode_11_black_box.mp4) | grasp the black box | 328 | 10.9 |
| [12](episode_12_black_box.mp4) | grasp the black box | 659 | 22.0 |
| [13](episode_13_black_box.mp4) | grasp the black box | 388 | 12.9 |
| [14](episode_14_black_box.mp4) | grasp the black box | 498 | 16.6 |
| [15](episode_15_black_box.mp4) | grasp the black box | 323 | 10.8 |
| [16](episode_16_orange_box.mp4) | grasp the orange box | 477 | 15.9 |
| [17](episode_17_orange_box.mp4) | grasp the orange box | 292 | 9.7 |
| [18](episode_18_orange_box.mp4) | grasp the orange box | 268 | 8.9 |
| [19](episode_19_orange_box.mp4) | grasp the orange box | 306 | 10.2 |

Totals: 10 x orange box (episodes 1-6, 16-19), 10 x black box (episodes 0, 7-15).
