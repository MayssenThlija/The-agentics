# Recorded demonstrations (SO-101, LeRobot)

All teleoperated episodes: the first 20 (grasp only) below, then `carton_30/` and `session_2/`.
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


## carton_30: the 33 newest recordings (`carton_30/`)

Task (exact text used for training): `grab the oragne box and put it into the cartonage`.
**Camera names are swapped in this set:** `wrist` (right half) is the FIXED OVERHEAD camera and
`front` (left half) is the camera on the gripper. The classic controller (`so101/scripts/serve_scripted.py`
on branch `so101-lerobot`) builds its demo library from exactly these episodes.

| episode | task | frames | seconds |
|---|---|---|---|
| [00](carton_30/episode_00_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 312 | 10.4 |
| [01](carton_30/episode_01_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 633 | 21.1 |
| [02](carton_30/episode_02_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 394 | 13.1 |
| [03](carton_30/episode_03_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 458 | 15.3 |
| [04](carton_30/episode_04_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 410 | 13.7 |
| [05](carton_30/episode_05_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 373 | 12.4 |
| [06](carton_30/episode_06_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 361 | 12.0 |
| [07](carton_30/episode_07_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 410 | 13.7 |
| [08](carton_30/episode_08_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 485 | 16.2 |
| [09](carton_30/episode_09_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 430 | 14.3 |
| [10](carton_30/episode_10_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 417 | 13.9 |
| [11](carton_30/episode_11_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 245 | 8.2 |
| [12](carton_30/episode_12_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 621 | 20.7 |
| [13](carton_30/episode_13_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 453 | 15.1 |
| [14](carton_30/episode_14_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 319 | 10.6 |
| [15](carton_30/episode_15_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 324 | 10.8 |
| [16](carton_30/episode_16_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 631 | 21.0 |
| [17](carton_30/episode_17_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 362 | 12.1 |
| [18](carton_30/episode_18_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 363 | 12.1 |
| [19](carton_30/episode_19_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 378 | 12.6 |
| [20](carton_30/episode_20_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 358 | 11.9 |
| [21](carton_30/episode_21_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 623 | 20.8 |
| [22](carton_30/episode_22_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 354 | 11.8 |
| [23](carton_30/episode_23_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 345 | 11.5 |
| [24](carton_30/episode_24_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 278 | 9.3 |
| [25](carton_30/episode_25_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 374 | 12.5 |
| [26](carton_30/episode_26_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 335 | 11.2 |
| [27](carton_30/episode_27_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 338 | 11.3 |
| [28](carton_30/episode_28_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 402 | 13.4 |
| [29](carton_30/episode_29_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 324 | 10.8 |
| [30](carton_30/episode_30_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 395 | 13.2 |
| [31](carton_30/episode_31_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 293 | 9.8 |
| [32](carton_30/episode_32_grab_the_oragne_box_and_put_it_into_the_cartonag.mp4) | grab the oragne box and put it into the cartonage | 415 | 13.8 |

## session_2: episodes 20-61 of the earlier sessions (`session_2/`)

Other camera placements than `carton_30` (overhead / side views changed between sessions).

| episode | task | frames | seconds |
|---|---|---|---|
| [20](session_2/episode_20_put_the_orange_box_in_the_zone.mp4) | put the orange box in the zone | 356 | 11.9 |
| [21](session_2/episode_21_grasp_the_orange_box.mp4) | grasp the orange box | 254 | 8.5 |
| [22](session_2/episode_22_grasp_the_orange_box.mp4) | grasp the orange box | 270 | 9.0 |
| [23](session_2/episode_23_grasp_the_orange_box.mp4) | grasp the orange box | 204 | 6.8 |
| [24](session_2/episode_24_grasp_the_orange_box.mp4) | grasp the orange box | 217 | 7.2 |
| [25](session_2/episode_25_put_the_orange_box_in_the_zone.mp4) | put the orange box in the zone | 231 | 7.7 |
| [26](session_2/episode_26_put_the_orange_box_in_the_zone.mp4) | put the orange box in the zone | 210 | 7.0 |
| [27](session_2/episode_27_put_the_orange_box_in_the_zone.mp4) | put the orange box in the zone | 225 | 7.5 |
| [28](session_2/episode_28_put_the_orange_box_in_the_zone.mp4) | put the orange box in the zone | 238 | 7.9 |
| [29](session_2/episode_29_put_the_orange_box_in_the_zone.mp4) | put the orange box in the zone | 208 | 6.9 |
| [30](session_2/episode_30_put_the_orange_box_in_the_zone.mp4) | put the orange box in the zone | 227 | 7.6 |
| [31](session_2/episode_31_put_the_orange_box_in_the_zone.mp4) | put the orange box in the zone | 235 | 7.8 |
| [32](session_2/episode_32_put_the_orange_box_in_the_zone.mp4) | put the orange box in the zone | 333 | 11.1 |
| [33](session_2/episode_33_put_the_orange_box_in_the_zone.mp4) | put the orange box in the zone | 301 | 10.0 |
| [34](session_2/episode_34_grab_the_orange_box_and_move_it_above_the_carton.mp4) | Grab the orange box and move it above the carton box and throw it inside | 338 | 11.3 |
| [35](session_2/episode_35_grab_the_orange_box_and_move_it_above_the_carton.mp4) | Grab the orange box and move it above the carton box and throw it inside | 487 | 16.2 |
| [36](session_2/episode_36_grasp_the_orange_box.mp4) | grasp the orange box | 130 | 4.3 |
| [37](session_2/episode_37_grab_the_orange_box_and_move_it_above_the_carton.mp4) | Grab the orange box and move it above the carton box and throw it inside | 124 | 4.1 |
| [38](session_2/episode_38_grab_the_black_box_and_put_it_into_the_carton_bo.mp4) | grab the black box and put it into the carton box | 214 | 7.1 |
| [39](session_2/episode_39_grab_the_orange_box_and_move_it_above_the_carton.mp4) | Grab the orange box and move it above the carton box and throw it inside | 448 | 14.9 |
| [40](session_2/episode_40_grab_the_orange_box_and_move_it_above_the_carton.mp4) | Grab the orange box and move it above the carton box and throw it inside | 243 | 8.1 |
| [41](session_2/episode_41_grab_the_black_box_and_put_it_into_the_carton_bo.mp4) | grab the black box and put it into the carton box | 72 | 2.4 |
| [42](session_2/episode_42_grab_the_black_box_and_put_it_into_the_carton_bo.mp4) | grab the black box and put it into the carton box | 414 | 13.8 |
| [43](session_2/episode_43_grab_the_orange_box_and_move_it_above_the_carton.mp4) | Grab the orange box and move it above the carton box and throw it inside | 304 | 10.1 |
| [44](session_2/episode_44_put_the_grey_thing_into_the_orage_one.mp4) | put the grey thing into the orage one | 344 | 11.5 |
| [45](session_2/episode_45_put_the_grey_thing_into_the_orage_one.mp4) | put the grey thing into the orage one | 298 | 9.9 |
| [46](session_2/episode_46_put_the_grey_thing_into_the_orage_one.mp4) | put the grey thing into the orage one | 310 | 10.3 |
| [47](session_2/episode_47_put_the_grey_thing_into_the_orage_one.mp4) | put the grey thing into the orage one | 284 | 9.5 |
| [48](session_2/episode_48_put_the_grey_thing_into_the_orage_one.mp4) | put the grey thing into the orage one | 260 | 8.7 |
| [49](session_2/episode_49_put_the_grey_thing_into_the_orage_one.mp4) | put the grey thing into the orage one | 238 | 7.9 |
| [50](session_2/episode_50_put_the_grey_thing_into_the_orage_one.mp4) | put the grey thing into the orage one | 253 | 8.4 |
| [51](session_2/episode_51_put_the_grey_thing_into_the_orage_one.mp4) | put the grey thing into the orage one | 632 | 21.1 |
| [52](session_2/episode_52_put_the_grey_thing_into_the_orage_one.mp4) | put the grey thing into the orage one | 373 | 12.4 |
| [53](session_2/episode_53_put_the_grey_thing_into_the_orage_one.mp4) | put the grey thing into the orage one | 353 | 11.8 |
| [54](session_2/episode_54_grab_the_black_box_and_put_it_into_the_carton_bo.mp4) | grab the black box and put it into the carton box | 251 | 8.4 |
| [55](session_2/episode_55_grab_the_black_box_and_put_it_into_the_carton_bo.mp4) | grab the black box and put it into the carton box | 262 | 8.7 |
| [56](session_2/episode_56_grab_the_black_box_and_put_it_into_the_carton_bo.mp4) | grab the black box and put it into the carton box | 233 | 7.8 |
| [57](session_2/episode_57_grab_the_black_box_and_put_it_into_the_carton_bo.mp4) | grab the black box and put it into the carton box | 272 | 9.1 |
| [58](session_2/episode_58_grab_the_black_box_and_put_it_into_the_carton_bo.mp4) | grab the black box and put it into the carton box | 288 | 9.6 |
| [59](session_2/episode_59_grab_the_black_box_and_put_it_into_the_carton_bo.mp4) | grab the black box and put it into the carton box | 227 | 7.6 |
| [60](session_2/episode_60_grab_the_black_box_and_put_it_into_the_carton_bo.mp4) | grab the black box and put it into the carton box | 888 | 29.6 |
| [61](session_2/episode_61_grab_the_black_box_and_put_it_into_the_carton_bo.mp4) | grab the black box and put it into the carton box | 161 | 5.4 |
