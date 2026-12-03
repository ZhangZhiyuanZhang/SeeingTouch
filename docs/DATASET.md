# SeeingTouch demonstrations: schema

## Contents

**Totals:** 600 teleoperated demonstrations, 279,217 frames at 30 fps, about 20 GB (19.97 GB, 18.6 GiB).

**Design:**
- 6 tasks; each task has 100 episodes, recorded as 10 alternating ABAB blocks of 10 episodes.
- Even blocks are LED-on and odd blocks are LED-off.
- Mode key `vision_led` means the LED display is ON. Mode key `vision_depth` means the LED display is OFF; DM-Tac is still recorded.
- Every block is a complete **LeRobotDataset v3.0** (`codebase_version: v3.0`, `robot_type: seeed_b601_rs_follower`).

| Task | LED-on episodes | LED-on frames | LED-off episodes | LED-off frames | index sha256 (on / off) |
|---|---|---|---|---|---|
| peg | 50 | 22,937 | 50 | 21,307 | `c9d272eeb7a6…` / `bddac1799a10…` |
| adapter | 50 | 27,648 | 50 | 24,271 | `3038edc56a0e…` / `bedf51d6f11a…` |
| clip | 50 | 21,871 | 50 | 19,554 | `4ee0d8d305a1…` / `1286b72cdb17…` |
| gear | 50 | 23,446 | 50 | 21,558 | `9c0f0113a303…` / `52b010a99394…` |
| plug | 50 | 22,375 | 50 | 20,832 | `0828e31b779a…` / `9d7bee03070c…` |
| usb | 50 | 27,873 | 50 | 25,545 | `6e389e4e80ff…` / `f43924ac031d…` |

## Layout (unchanged on release)

```
seeing_touch_<task>_abab_100/
  <task>/vision_led/block_000, block_002, ... block_008     LED on   (5 blocks x 10 episodes)
  <task>/vision_depth/block_001, block_003, ... block_009   LED off  (5 blocks x 10 episodes)
    block_NNN/data/chunk-000/file-*.parquet                 frame table
    block_NNN/videos/observation.images.{front,wrist}/...   AV1 MP4, 640x480, 30 fps
    block_NNN/meta/info.json, stats.json, tasks.parquet, episodes/   LeRobot v3.0 metadata
    block_NNN/seeing_touch.json                             acquisition contract + conditions (sanitized)
  protocol/<task>_abab_100.json, <task>_<mode>_block_NNN.json   collection protocol (block order, per-block plans)
release/episodes.csv            one row per episode: task, mode, led_display, block, episode, frames, fps, split
release/dataset_index.json      paper episode-index hashes (= configs/dataset_index.json)
release/splits/<task>_<mode>.json   exact 45 train / 5 val episodes used in the paper
```

## Frame schema (27 features, identical in all 60 blocks except the depth key)

| Feature | dtype | shape | Meaning |
|---|---|---|---|
| `observation.images.front`, `observation.images.wrist` | video (AV1) | 480x640x3 | RGB cameras. In LED-on blocks the wrist view shows the LED display. |
| `observation.state` | float32 | 7 | joint positions (deg) + gripper; policy input |
| `action` | float32 | 7 | teleoperation target joint positions; policy target |
| `observation.follower_joint_deg`, `action.follower_target_deg` | float32 | 7 | raw follower joints / targets (deg) |
| `analysis.dmtac_depth` (LED on) or `observation.dmtac_depth` (LED off) | float32 | 240x320 | raw DM-Tac deformation map (SDK units, unclipped). Under `analysis.` in LED-on blocks so that LED policies cannot consume it. |
| `observation.dmtac_timestamp_ns`, `observation.dmtac_frame_id`, `observation.dmtac_age_s`, `observation.dmtac_valid`, `observation.dmtac_repeated_content` | int64 / float32 / uint8 | 1 | DM-Tac synchronisation and validity |
| `observation.led_depth_frame_id`, `observation.led_ack_timestamp_ns`, `observation.led_mode`, `observation.led_verified` | int64 / uint8 | 1 | which DM-Tac frame the LED showed, controller ACK time, LED mode, verification flag |
| `observation.tick_timestamp_ns`, `observation.robot_timestamp_ns`, `observation.front_host_timestamp_ns`, `observation.wrist_host_timestamp_ns`, `observation.front_valid`, `observation.wrist_valid` | int64 / uint8 | 1 | monotonic host timestamps (capture-return, not exposure) and camera validity |
| `timestamp`, `frame_index`, `episode_index`, `index`, `task_index` | LeRobot standard | 1 | standard LeRobot indexing; the task strings are `peg`, `adapter`, `clip`, `gear`, `plug`, `usb` |

**`seeing_touch.json` (per block)** records:
- the acquisition contract: cameras, policy keys, depth shape and scale, timestamp convention;
- the LED mapping used: range [0, 0.8], rainbow colormap, no flips, no threshold;
- the block, round, order, condition id and success criterion.

## LeRobot compatibility and the losslessness audit

| Check | Result |
|---|---|
| Blocks load with `LeRobotDataset` (pinned upstream `4aaff99b`) | yes |
| Upstream `src/lerobot/datasets` modified in the research fork? | no (identical to upstream) |
| Round trip: 3 blocks (peg LED-on 000, peg LED-off 001, usb LED-on 008), loaded through LeRobot vs raw parquet and raw video | numeric columns and depth bit-identical; video decode max abs diff 0.0 |
| Paper preprocessing reproduced from raw blocks (peg on/off, gear on) | index arrays equal; 80 images and all checked depth frames bit-identical |
| Merging blocks with upstream `aggregate_datasets` | **fails**: ArrowTypeError on the 2-D float32 depth column |

**Decision: no conversion.**
- The data is already v3.0.
- Re-encoding or merging would either be lossy (video) or currently fail (2-D depth).
- The release therefore ships the 60 blocks byte-for-byte; only the `seeing_touch.json` and protocol sidecars are rewritten.
- A merged-per-task variant can be added later, once upstream supports 2-D array features in aggregation. The release does not depend on it.

## Sanitization

- The only private information in the data is the absolute workstation path (which contains a username) in:
  - `seeing_touch.json` → `experiment.plan`;
  - the per-block protocol files' `plan`.
- `scripts/prepare_dataset_release.py` rewrites both as dataset-relative paths.
- The script writes new sidecar files, so the originals are never touched.
- It refuses to finish if any staged `.json`, `.csv` or `.md` file still contains an absolute path.
- Parquet and video files contain no path or user metadata. The video container tags are generic (encoder only).

## Release

- **Hugging Face:** [`ZhiyuanZhangZhiyuan/SeeingTouch`](https://huggingface.co/datasets/ZhiyuanZhangZhiyuan/SeeingTouch), CC BY 4.0.
- **Contents:** all 600 episodes (60 blocks), staged with `scripts/prepare_dataset_release.py`. Large files are byte-identical to the recordings; only the sidecars were sanitized.
- **Video review:** before upload, frames sampled at 1 fps from every front and wrist video (about 18.6k frames) were checked with face and person detectors and by eye on per-task contact sheets.

```bash
hf download ZhiyuanZhangZhiyuan/SeeingTouch --repo-type dataset --local-dir data
SEEINGTOUCH_DATA=data pytest -q -m data      # index hashes and splits reproduce from the downloaded blocks
```

Each block is a complete LeRobotDataset v3.0:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset   # pinned upstream LeRobot (pip install -e ".[lerobot]")
ds = LeRobotDataset("seeingtouch/peg_vision_led_block_000", root="data/seeing_touch_peg_abab_100/peg/vision_led/block_000")
```

The blocks are not merged into one dataset per task. Upstream `aggregate_datasets` cannot yet merge the 2-D float32 depth
column, and re-encoding the videos would be lossy.
