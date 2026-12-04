# SeeingTouch: Grounding Touch in Vision for Contact-Rich Manipulation

[Project page](https://seeingtouch.github.io/) · [Dataset](https://huggingface.co/datasets/ZhiyuanZhangZhiyuan/SeeingTouch) · [Models](https://huggingface.co/ZhiyuanZhangZhiyuan/SeeingTouch-Models) · [Supplementary video](https://drive.google.com/file/d/1YeFCCDzNoKgERpm5EkdrldR-uEc0rcor/view?usp=drive_link) · [arXiv](https://arxiv.org/abs/2612.06044)

[Zhiyuan Zhang](https://zhangzhiyuanzhang.github.io/personal_website/)<sup>1</sup>, Md Rakibul Islam Prince<sup>1</sup>, Katherine Pesetski<sup>1</sup>, Davood Soleymanzadeh<sup>2</sup>, Bihao Zhang<sup>2</sup>, Jiuzhou Lei<sup>2</sup>, Yicong Wang<sup>1</sup>, Parth Yadav<sup>1</sup>, Adyaa Khera<sup>1</sup>, Cyrus Chan<sup>1</sup>, Beiwen Li<sup>3</sup>, Xiao Liang<sup>2</sup>, Minghui Zheng<sup>2</sup>, Yu She<sup>1,*</sup>

<sup>1</sup>Purdue University · <sup>2</sup>Texas A&M University · <sup>3</sup>University of Georgia · <sup>*</sup>Corresponding author

SeeingTouch renders tactile feedback on a small RGB LED display mounted on the robot gripper, so an ordinary
vision-based policy perceives touch through its own cameras, with no tactile encoder or fusion module.
SeeingTouch-WAM adds training-only predictive supervision: a latent world model aligned with a frozen DM-Tac VAE.
That supervision is discarded at deployment.

This repository is the paper's implementation as a lightweight Python package. It is **not a LeRobot fork**: training,
evaluation and inference are plain PyTorch. Robot integration uses a pinned upstream LeRobot release as an optional extra.

## What is included

| Module | Content | Paper |
|---|---|---|
| `seeingtouch.policy` | ResNet-18 (ImageNet, FrozenBatchNorm) + flow-matching Transformer: 50-step chunks, 30 executed, 10 Euler steps from x₁ = 0 | Sec. III-B, Eq. 2 |
| `seeingtouch.wam` | Latent world model: L_pred, L_align (masked InfoNCE, κ = 0.07) and L_tac; EMA target; frozen DM-Tac VAE teacher | Sec. III-C, Eqs. 3–5 |
| `seeingtouch.led` | Canonical contact map → 13×9 RGB LED (fixed range [0, 0.8], rainbow); serial frame format | Sec. III-A, Eq. 1 |
| `seeingtouch.sensors` | Frozen GelSight Mini and FlexiTac → DM-Tac canonical-map adapters (array in, array out) | Sec. IV, cross-sensor |
| `seeingtouch.dataset` | LeRobotDataset v3.0 blocks → validated episode index, 224×224 RGB / depth caches, exact 45/5 splits | Sec. IV |
| `seeingtouch.training` | Policy training and offline evaluation (VAE training: `seeingtouch.wam.tactile_vae`) | Sec. IV |
| `seeingtouch.inference` | Deployment runtime (same preprocessing as training); conservative LeRobot `Robot` adapter | — |

| Method key | Paper name | Training data |
|---|---|---|
| `vision_led` | SeeingTouch | LED-on demonstrations |
| `vision_led_wam` | SeeingTouch-WAM | LED-on demonstrations |
| `vision_only` | Vision baseline | LED-off demonstrations |
| `vision_only_wam` | Vision+WAM ablation | LED-off demonstrations |

The tactile-encoder baselines (CNN, T3, Sparsh, AnyTouch2) are **not included**. They depend on third-party pretrained weights
with their own licences; see `LICENSE_AUDIT.md`.

**Scope of each part:**

| Part | Needs | Tested by this release |
|---|---|---|
| **Standalone** (data preparation, VAE and policy training, offline evaluation, latency benchmark, LED rendering, sensor adapters) | Python ≥ 3.10, PyTorch; no robot, no LeRobot | yes: unit tests, golden-action tests for all released checkpoints, dataset round trip |
| **Optional LeRobot** (`pip install -e ".[lerobot]"`) | pinned upstream LeRobot `4aaff99b` | the adapter is tested with **mock robots only** |
| **Hardware** (robot, cameras, DM-Tac / GelSight Mini / FlexiTac sensors, LED controller) | your robot, the vendor SDKs, LED controller firmware | **not tested by this package**; the paper's controller is not released (see below) |

## Install

```bash
git clone https://github.com/ZhangZhiyuanZhang/SeeingTouch.git && cd SeeingTouch
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"          # torch 2.11, torchvision 0.26, numpy 2.2, pyarrow, PyAV, OpenCV, Pillow, safetensors
pytest -q                         # hardware-free tests; tests that need data/checkpoints are skipped until provided
pip install -e ".[lerobot,led]"   # optional: pinned upstream LeRobot (robot integration) and pyserial (LED controller)
```

torchvision fetches the ImageNet ResNet-18 weights (`resnet18-f37072fd.pth`, checked by hash) once, when training from scratch.
They are not needed to load the released checkpoints.

## Data and checkpoints

```bash
pip install -U huggingface_hub    # provides the `hf` command
hf download ZhiyuanZhangZhiyuan/SeeingTouch --repo-type dataset --local-dir data   # 600 episodes, 20 GB
hf download ZhiyuanZhangZhiyuan/SeeingTouch-Models --local-dir checkpoints        # 12 policies + 4 VAE teachers
# one task only, e.g. Peg:  hf download ZhiyuanZhangZhiyuan/SeeingTouch --repo-type dataset --local-dir data \
#                             --include "seeing_touch_peg_abab_100/*" --include "release/*"
export SEEINGTOUCH_DATA=$PWD/data SEEINGTOUCH_CACHE=$PWD/cache SEEINGTOUCH_CHECKPOINTS=$PWD/checkpoints
pytest -q                         # adds index/split reproduction from the raw data and golden actions for all checkpoints
```

Each checkpoint is provided as `.safetensors` (recommended: no pickle) and as the original `.pt`. Both formats load
through the same functions and give identical actions. See the [model card](https://huggingface.co/ZhiyuanZhangZhiyuan/SeeingTouch-Models)
and `CHECKPOINT_MANIFEST.md`.

## Reproduce

All commands are hardware-free. They are shown for Gear; the other tasks are `peg adapter clip plug usb`.

```bash
# 1. validated index + 224x224 RGB cache + DM-Tac depth cache (~14 GB per task and mode)
seeingtouch prepare --task gear --mode vision_led   --data-root $SEEINGTOUCH_DATA
seeingtouch prepare --task gear --mode vision_depth --data-root $SEEINGTOUCH_DATA   # needed for the VAE / vision_only

# 2. offline evaluation of a released checkpoint: validation flow-matching loss and action MAE on the paper's split
seeingtouch evaluate  --checkpoint checkpoints/gear/vision_led_wam.safetensors
seeingtouch benchmark --checkpoint checkpoints/gear/vision_led_wam.safetensors    # inference latency

# 3. DM-Tac VAE teacher (paper: 15k steps). Peg's teacher serves Peg, Adapter and Gear; Clip, Plug and USB have their own.
seeingtouch vae-train    --task peg --output runs/tactile_vae/peg --steps 15000
seeingtouch vae-diagnose --task peg --checkpoint runs/tactile_vae/peg/best.pt   # quality gate; on pass writes runs/tactile_vae/peg/teacher.pt
#    or use the released teacher: checkpoints/teachers/dmtac_vae_peg.safetensors

# 4. policies (paper defaults: 20k steps, batch 32, AdamW lr 1e-4 / 1e-5 backbone, seed 0; best validation checkpoint)
seeingtouch train --task gear --method vision_led     --output runs/gear/vision_led
seeingtouch train --task gear --method vision_led_wam --vae-teacher checkpoints/teachers/dmtac_vae_peg.safetensors --output runs/gear/vision_led_wam
seeingtouch evaluate --checkpoint runs/gear/vision_led_wam/best.pt
```

**Exact settings:**
- `configs/paper_methods.json`: every training argument of the 12 paper policies and 4 teachers, including the selected checkpoint steps.
- `configs/splits/`: the exact 45/5 episode splits.
- `configs/dataset_index.json`: the episode-index hashes. A rebuilt index must match them; `tests/test_dataset.py` checks this.

**Determinism.**
- The released checkpoints reproduce the research code's actions exactly on CPU.
- Retraining runs on CUDA with bfloat16, so retrained weights are close to, but not bit-identical with, the released ones.

## Robot deployment (read before use)

```python
from seeingtouch.inference.lerobot_adapter import SeeingTouchLeRobotPolicy, SafetyFilter, run_episode
policy = SeeingTouchLeRobotPolicy("checkpoints/gear/vision_led_wam.safetensors", device="cuda")
safety = SafetyFilter(lower=..., upper=..., max_step=...)   # your robot's joint limits and per-step limits (required)
run_episode(robot, policy, safety, allow_hardware=True, max_duration_s=60)   # robot: a connected LeRobot Robot
```

**What the policy expects:**
- `vision_led*` policies expect the **physical LED display to be lit** by the live tactile signal. Use `seeingtouch.led` together with your own LED controller firmware.
- Observations and actions are joint positions in the dataset's units (7-D, degrees and gripper).
- The policies were trained on one robot and camera setup (reBot B601 arm, front and wrist cameras, gripper-mounted 13×9 LED matrix). They are task-specific and are not expected to transfer to other robots or scenes without new demonstrations.

**Limitations of this package:**
- The paper's robot evaluation used a reBot-specific 250 Hz MIT impedance bridge with protective HOLD/return logic. That controller is **not** part of this release.
- The adapter has been tested with mock robots only; robot support has not been validated by this package.
- Start with conservative limits, a hardware E-stop and supervision.
- The DM-Tac, GelSight and FlexiTac SDKs and the LED controller firmware are not included. The sensor adapters operate on arrays.

## Repository layout

| Path | Content |
|---|---|
| `src/seeingtouch/` | the package (module provenance: `docs/SOURCE_PROVENANCE.md`) |
| `configs/` | paper method configs, splits, dataset-index hashes |
| `scripts/export_checkpoint.py`, `scripts/convert_to_safetensors.py` | checkpoint export (sanitized, deploy-only) and safetensors conversion |
| `scripts/prepare_dataset_release.py` | lossless staging of the demonstrations for the dataset release |
| `tests/` | unit, reproduction and golden-action tests (`tests/golden/`) |
| `docs/DATASET.md` | dataset schema |
| `CHECKPOINT_MANIFEST.md`, `release/checkpoint_manifest.json` | checkpoint hashes and configuration mapping |
| `LICENSE_AUDIT.md` | dependencies, licences, third-party material not included |

## Licence

- **Code:** [Apache License 2.0](LICENSE).
- **Dataset and model checkpoints:** CC BY 4.0, as stated on their Hugging Face pages.

## Citation

Please cite the arXiv preprint:

```bibtex
@misc{zhang2026seeingtouch,
  title         = {{SeeingTouch}: Grounding Touch in Vision for Contact-Rich Manipulation},
  author        = {Zhang, Zhiyuan and Prince, Md Rakibul Islam and Pesetski, Katherine and Soleymanzadeh, Davood and Zhang, Bihao and Lei, Jiuzhou and Wang, Yicong and Yadav, Parth and Khera, Adyaa and Chan, Cyrus and Li, Beiwen and Liang, Xiao and Zheng, Minghui and She, Yu},
  year          = {2026},
  eprint        = {2612.06044},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.06044}
}
```

Contact: Zhiyuan Zhang (zhan5570@purdue.edu) and Yu She (shey@purdue.edu, corresponding author).
