# Checkpoint manifest (v0.1.0)

Machine-readable source of truth: `release/checkpoint_manifest.json`.

**Exported checkpoints:**
- Every released file is a **sanitized, deploy-only export** made by `scripts/export_checkpoint.py`.
- It keeps the visual encoder, the flow-matching core, the normalisation statistics, the exact split, the step and the training history.
- Optimizer, RNG and WAM-head state are dropped, and absolute paths are removed.
- `original_sha256` identifies the research checkpoint that was used for the V11 robot evaluation (Table II).
- `release_sha256` identifies the file to upload.
- CPU action chunks of each released file equal the original exactly: maximum absolute difference 0.0°, checked against the research code before release and by the golden test `tests/test_checkpoints.py`.

**Shared settings (all 12 policies):**
- ResNet-18 ImageNet weights sha256 `f37072fd…`; horizon 50; 30 executed steps; 10 Euler steps; zero-noise start; d = 256, 4 layers, 8 heads.
- WAM policies use K = 15, λ_pred = 0.1, λ_align = 0.05, λ_tac = 0.05, κ = 0.07 and EMA 0.995 (full config in `configs/paper_methods.json`).

## Policies

| Task | Method | Step | Teacher | Release file | release sha256 | original sha256 | MB | V11 success % |
|---|---|---|---|---|---|---|---|---|
| peg | SeeingTouch (`vision_led`) | 10000 | — | `checkpoints/peg/vision_led.pt` | `b35e6f629e5f4baa…` | `a9c59c5d7f54bfc0…` | 59.9 | 75 |
| peg | SeeingTouch-WAM (`vision_led_wam`) | 18000 | dmtac_vae_peg | `checkpoints/peg/vision_led_wam.pt` | `8a2e2b72e45ccf41…` | `5a9bc6dd3cace138…` | 59.9 | 90 |
| adapter | SeeingTouch (`vision_led`) | 20000 | — | `checkpoints/adapter/vision_led.pt` | `b84b959d9b98a349…` | `4d13d19157f6ab7a…` | 59.9 | 30 |
| adapter | SeeingTouch-WAM (`vision_led_wam`) | 18000 | dmtac_vae_peg | `checkpoints/adapter/vision_led_wam.pt` | `68e2f141d1fc8772…` | `56c67809f9577bbe…` | 59.9 | 50 |
| clip | SeeingTouch (`vision_led`) | 16000 | — | `checkpoints/clip/vision_led.pt` | `4fdb5afbbdc4ab6e…` | `d4a7b785767e8c44…` | 59.9 | 70 |
| clip | SeeingTouch-WAM (`vision_led_wam`) | 16000 | dmtac_vae_clip | `checkpoints/clip/vision_led_wam.pt` | `98b6123b129b7556…` | `f0e57ca17fe7b42a…` | 59.9 | 90 |
| gear | SeeingTouch (`vision_led`) | 20000 | — | `checkpoints/gear/vision_led.pt` | `ae0c8b8becc6674d…` | `0ae5955ab651fe96…` | 59.9 | 75 |
| gear | SeeingTouch-WAM (`vision_led_wam`) | 20000 | dmtac_vae_peg | `checkpoints/gear/vision_led_wam.pt` | `fe6d1c50f7dacd7d…` | `f4a757e47fbf4289…` | 59.9 | 85 |
| plug | SeeingTouch (`vision_led`) | 20000 | — | `checkpoints/plug/vision_led.pt` | `6ae6a69aba17d544…` | `9ebb01ff6ae63f0e…` | 59.9 | 30 |
| plug | SeeingTouch-WAM (`vision_led_wam`) | 20000 | dmtac_vae_plug | `checkpoints/plug/vision_led_wam.pt` | `923d4279aba1bdb8…` | `99374af7a96f2b14…` | 59.9 | 70 |
| usb | SeeingTouch (`vision_led`) | 10000 | — | `checkpoints/usb/vision_led.pt` | `8e142c8efe882e6a…` | `527acfd309983705…` | 59.9 | 35 |
| usb | SeeingTouch-WAM (`vision_led_wam`) | 12000 | dmtac_vae_usb | `checkpoints/usb/vision_led_wam.pt` | `83c0c66335aadca5…` | `0617133ec62c297b…` | 59.9 | 25 |

## DM-Tac VAE teachers (training-only; needed to retrain SeeingTouch-WAM, not to deploy)

| Teacher | Used by | Latent dim | Release file | release sha256 | original sha256 | MB |
|---|---|---|---|---|---|---|
| `dmtac_vae_peg` | peg, adapter, gear | 1344 | `checkpoints/teachers/dmtac_vae_peg.pt` | `cdeab7a6393a6e88…` | `e4ff43194906956c…` | 10.0 |
| `dmtac_vae_clip` | clip | 1344 | `checkpoints/teachers/dmtac_vae_clip.pt` | `23ee1f3418b81260…` | `dc05eedb152e194e…` | 10.0 |
| `dmtac_vae_plug` | plug | 1344 | `checkpoints/teachers/dmtac_vae_plug.pt` | `9bb645de932aee7f…` | `ae9bb6f72f4af5e1…` | 10.0 |
| `dmtac_vae_usb` | usb | 1344 | `checkpoints/teachers/dmtac_vae_usb.pt` | `fa3312adfb2bafea…` | `131954f75c229310…` | 10.0 |

**Total size:** 759 MB.

**Published files:** [`ZhiyuanZhangZhiyuan/SeeingTouch-Models`](https://huggingface.co/ZhiyuanZhangZhiyuan/SeeingTouch-Models), CC BY 4.0.
- Every checkpoint is published twice: as the original `.pt` file (the hash above; loading it needs `torch.load(..., weights_only=False)`, so only trust the official file) and as `.safetensors` (no pickle).
- The safetensors copy stores the tensors in the body and the rest of the checkpoint dict (config, split, metadata, history) as JSON metadata. `seeingtouch.checkpoint_io.load_checkpoint_file` rebuilds the identical dict.
- `tests/test_checkpoints.py` runs the golden-action test on both formats, and checks that teacher weights and latents are equal.
- Hashes of both formats are in `release/checkpoint_manifest.json`.

**Baselines.** The Vision and Vision+WAM baseline checkpoints are not exported, because Table II reports them only as comparisons. They can be added with the same script.
