"""SeeingTouch command line (hardware-free).

  prepare        validated episode index + 224x224 RGB cache + DM-Tac depth cache for one (task, mode)
  vae-train      train the DM-Tac tactile VAE (both modes, train episodes only)
  vae-diagnose   validation diagnostics + quality gate; writes the frozen teacher artefact teacher.pt on pass
  train          train vision_only / vision_led / vision_led_wam / vision_only_wam (resumes from <output>/last.pt)
  evaluate       validation flow-matching loss and action MAE of a checkpoint
  benchmark      inference latency (raw RGB -> ResNet18 -> flow-matching chunk)
Adapted from the research CLI (resnet_fm/cli.py); the rollout continuity diagnostics are not included.
"""
from __future__ import annotations

import argparse
import json

from .dataset.cache import DEFAULT_CACHE


def cmd_prepare(args):
    from .dataset.cache import prepare_cache

    print(json.dumps(prepare_cache(args.task, args.mode, args.data_root, args.cache_root), indent=2))


def cmd_benchmark(args):
    from .inference.runtime import ResNetFMRuntime

    print(json.dumps(ResNetFMRuntime(args.checkpoint, args.device).benchmark(args.iterations), indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="seeingtouch", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(s):
        s.add_argument("--task", required=True)
        s.add_argument("--data-root", default=None, help="folder containing the six task folders seeing_touch_<task>_abab_100 "
                                                          "(default: $SEEINGTOUCH_DATA or ./data)")
        s.add_argument("--cache-root", default=str(DEFAULT_CACHE))
        return s

    s = common(sub.add_parser("prepare"))
    s.add_argument("--mode", required=True, choices=["vision_depth", "vision_led"], help="vision_depth = LED off, vision_led = LED on")
    s.set_defaults(fn=cmd_prepare)
    from .training import train_policy
    from .wam import tactile_vae

    tactile_vae.add_commands(sub, common)
    train_policy.add_commands(sub, common)
    s = sub.add_parser("benchmark")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--device", default="cuda")
    s.add_argument("--iterations", type=int, default=50)
    s.set_defaults(fn=cmd_benchmark)
    args = p.parse_args(argv)
    if getattr(args, "data_root", None) and args.command == "prepare":
        args.data_root = f"{args.data_root.rstrip('/')}/seeing_touch_{args.task}_abab_100"
    args.fn(args)


if __name__ == "__main__":
    main()
