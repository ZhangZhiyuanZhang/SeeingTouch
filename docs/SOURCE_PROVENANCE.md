# Source provenance

Each released module was extracted from the authors' research repository by an auditable script; the first line of every
extracted file states its origin and edits. Numerical equivalence with the research code is verified (see CHECKPOINT_MANIFEST.md).

| Release module | Research source | Edits |
|---|---|---|
| `src/seeingtouch/policy/flow_matching.py` | `dino_fm/model.py` | tactile-baseline imports routed to _tactile_baselines (not released); aliases FlowMatchingPolicy/FlowMatchingConfig |
| `src/seeingtouch/wam/latent_wam.py` | `resnet_fm/model.py (WAM part)` | WAMConfig + WAM section of resnet_fm/model.py moved verbatim; VAE import path |
| `src/seeingtouch/policy/resnet_fm.py` | `resnet_fm/model.py` | WAM classes moved to seeingtouch.wam.latent_wam (re-imported here); tactile-baseline imports routed to _tactile_baselines |
| `src/seeingtouch/wam/tactile_vae.py` | `resnet_fm/vae.py` | import paths; --output made required (no repository default) |
| `src/seeingtouch/dataset/blocks.py` | `dino_fm/data.py` | removed build_vision_cache (DINOv3 features) and build_tactile_cache (tactile-encoder baselines); rest verbatim |
| `src/seeingtouch/dataset/cache.py` | `resnet_fm/data.py` | env-configurable data/cache roots (no absolute paths); index always rebuilt by the validated builder instead of copying a DINO-FM cache |
| `src/seeingtouch/training/train_policy.py` | `resnet_fm/train.py` | import paths; --vae-teacher has no repository default |
| `src/seeingtouch/inference/runtime.py` | `resnet_fm/runtime.py` | import paths only |
| `src/seeingtouch/sensors/gelsight_mini.py` | `tac_sensors/gelsight_led/gs_dmtac_adapter.py` | verbatim (array-in/array-out; no vendor SDK import) |
| `src/seeingtouch/sensors/flexitac.py` | `tac_sensors/flexitac_led/flexitac_dmtac_adapter.py` | verbatim (array-in/array-out; no vendor SDK import) |
| `src/seeingtouch/led/render.py` | `tac_sensors/dmtac/seeing_touch.py` (`rainbow_black`, `convert`, `packet`) | verbatim functions + `LEDMapping`/`render_led` wrappers (new) |
| `src/seeingtouch/led/serial_display.py` | `src/lerobot/seeing_touch/producer.py` (`send_led`) | same write/ACK logic as a small class (new) |
| `src/seeingtouch/sensors/configs/*.json` | `tac_sensors/{gelsight_led,flexitac_led}/*_adapter_final.json` | frozen paper adapters; absolute paths in FlexiTac provenance notes replaced by repository-relative paths (parameter hash unchanged) |
| `src/seeingtouch/inference/lerobot_adapter.py`, `src/seeingtouch/cli.py`, `src/seeingtouch/_tactile_baselines.py` | — | new for the release (CLI adapted from `resnet_fm/cli.py`) |

Not extracted: earlier research variants (`led_act*`, `led_wam`, `sc_wam`, `dino_fm` DINOv3 path, `benchmark`), the tactile-encoder
baselines, the robot rollout stack (`lerobot.rollout.*`, `lerobot_rollout_vitac.py`, MIT bridge), the DM-Tac producer/IPC, vendor SDKs,
analysis/plotting scripts, the manuscript and the project websites.
