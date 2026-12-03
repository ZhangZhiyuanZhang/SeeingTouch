# Dependency, licence and privacy audit (v0.1.0)

## Project licence
- **Code:** Apache License 2.0 (`LICENSE`), the same licence as upstream LeRobot.
- **Dataset and checkpoints:** CC BY 4.0 (stated on the Hugging Face dataset and model cards).

## Runtime dependencies (versions used for all paper results; Python 3.12.15)

| Package | Version | Licence | Use | Redistributed? |
|---|---|---|---|---|
| torch | 2.11.0 | BSD-3-Clause | models, training | no (pip dependency) |
| torchvision | 0.26.0 | BSD-3-Clause | ResNet-18, FrozenBatchNorm2d, ImageNet weights `resnet18-f37072fd` (BSD-3) | no |
| numpy | 2.2.6 | BSD-3-Clause | arrays | no |
| pyarrow | 26.0.1 | Apache-2.0 | parquet | no |
| av (PyAV) | 15.1.0 | BSD-3-Clause; wheels bundle FFmpeg (LGPL-2.1+) | AV1 decode | no (dynamically linked, unmodified) |
| opencv-python-headless | 4.10.0.84 | Apache-2.0 (OpenCV); wheels bundle LGPL FFmpeg | resize, colour | no |
| pillow | 12.3.0 | MIT-CMU (HPND) | images | no |
| safetensors | 0.8.0 | Apache-2.0 | checkpoint files | no |
| pyserial (extra `led`) | 3.5 | BSD-3-Clause | LED controller serial | no |
| lerobot (extra `lerobot`) | git `4aaff99be4a1d81568c08c8f0296b41b40c99ec4` | Apache-2.0 | robot `Robot` interface, dataset loading | no (pinned upstream; unmodified) |
| pytest (extra `test`) | ≥8 | MIT | tests | no |

All dependencies are permissive or LGPL with dynamic linking, and they are compatible with an Apache-2.0 release.

## Code provenance
- All code in `src/seeingtouch/` was written by the SeeingTouch authors. It was extracted from untracked files in the research fork; see `docs/SOURCE_PROVENANCE.md`.
- No upstream LeRobot source is copied. The package does not import `lerobot`, except optionally in `inference/lerobot_adapter.py`; `tests/test_import.py` enforces this.
- The torchvision ResNet-18 and FrozenBatchNorm2d are used through the API and are not copied.

**Upstream modifications required: none.**
- The research fork changed or added files only in its robot-rollout stack: `lerobot.rollout.*`, `lerobot_rollout_vitac.py`, the reBot plugin and the camera and teleop modules.
- None of those files is needed by this release.
- `src/lerobot/datasets` is identical to upstream.

## Third-party material that is NOT included and must NOT be redistributed

| Item | Licence | Status |
|---|---|---|
| `dmrobotics` 0.1.3, the DM-Tac SDK (vendor: DM Robotics; package author Yipai Du) | **none declared** | **Not included.** Users must obtain it from the vendor. The release only consumes recorded depth maps or arrays. |
| `gsrobotics`, the GelSight SDK (`Reconstruction3D`, `nnmini.pt`) | **GPL-3.0** | **Not included or imported.** The GelSight adapter takes an already-reconstructed depth array as input, so the package stays non-GPL. |
| FlexiTac driver and firmware | vendor | not included; the adapter takes raw frames as arrays |
| RP2040 LED controller firmware | authors' own; **source not located** | **not included**; only the serial frame protocol is documented and implemented (`led/serial_display.py`) |
| Tactile-encoder baseline weights (T3, Sparsh, AnyTouch2) and their wrapper code | third-party (various) | not included |
| reBot B601 plugin `lerobot_robot_seeed_b601`, MIT impedance bridge | Seeed / authors' fork | not included |

## Personal metadata and private information

| Location | Finding | Handling |
|---|---|---|
| dataset `seeing_touch.json` → `experiment.plan`, protocol `plan` | absolute path with username | rewritten to relative paths by `scripts/prepare_dataset_release.py` (fails if any remain) |
| research checkpoints `config.vae_teacher`, `meta` (cache, output directory, torch-hub path), `history` | absolute paths | `scripts/export_checkpoint.py` replaces them with ids or relative names and asserts none remain; `tests/test_checkpoints.py` re-checks |
| FlexiTac adapter config provenance notes | absolute paths | replaced by relative paths; numerical parameter hash unchanged |
| dataset parquet, video container tags | no user or host metadata (encoder tag only) | none needed |
| camera videos | could show people in the background | reviewed before upload: face and person detectors on 1-fps samples of all 120 videos, plus per-task contact sheets |
| e-mail addresses, names, hostnames in release tree | only the authors' names and the two contact addresses in `README.md` / `pyproject.toml` | intended |

**Git history:**
- This repository starts from a fresh history. The research fork's history is not included.

**Excluded entirely:**
- the manuscript (all versions) and both project websites;
- rollout videos and logs;
- analysis and plotting scripts;
- earlier research variants (`led_act*`, `led_wam`, `sc_wam`, DINOv3 path);
- internal audit scripts and reports, which contain local paths.
