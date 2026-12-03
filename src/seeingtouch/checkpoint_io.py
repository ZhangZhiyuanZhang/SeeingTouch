"""Checkpoint file I/O: the original PyTorch pickle (.pt) or an equivalent safetensors file (.safetensors).

A SeeingTouch checkpoint is a nested dict (config, model state, normalisation statistics, split, metadata, history).
`save_safetensors` stores every tensor in the safetensors body and the remaining (JSON-serialisable) structure in the
header metadata, so `load_checkpoint_file` rebuilds the *same* dict without unpickling arbitrary Python objects.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

_KEY = "seeingtouch_checkpoint"
_T, _TUP = "__tensor__", "__tuple__"


def _split(obj, path, tensors):
    if torch.is_tensor(obj):
        tensors[path] = obj.detach().cpu().contiguous()
        return {_T: path}
    if isinstance(obj, dict):
        if not all(isinstance(k, str) for k in obj):
            raise TypeError(f"non-string dict key under {path or '<root>'}")
        if _T in obj or _TUP in obj:
            raise ValueError(f"reserved key under {path or '<root>'}")
        return {k: _split(v, f"{path}.{k}" if path else k, tensors) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return {_TUP: [_split(v, f"{path}.{i}", tensors) for i, v in enumerate(obj)]}
    if isinstance(obj, list):
        return [_split(v, f"{path}.{i}", tensors) for i, v in enumerate(obj)]
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    raise TypeError(f"unsupported type {type(obj).__name__} under {path}")


def _join(obj, tensors):
    if isinstance(obj, dict):
        if set(obj) == {_T}:
            return tensors[obj[_T]]
        if set(obj) == {_TUP}:
            return tuple(_join(v, tensors) for v in obj[_TUP])
        return {k: _join(v, tensors) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_join(v, tensors) for v in obj]
    return obj


def save_safetensors(ck: dict, path) -> None:
    from safetensors.torch import save_file

    tensors: dict = {}
    tree = _split(ck, "", tensors)
    save_file(tensors, str(path), metadata={_KEY: json.dumps(tree, allow_nan=True)})


def load_checkpoint_file(path) -> dict:
    """Load a checkpoint dict from .safetensors (no pickle) or .pt (torch.load, trusted files only)."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if _KEY not in meta:
                raise ValueError(f"not a SeeingTouch safetensors checkpoint: {path}")
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        return _join(json.loads(meta[_KEY]), tensors)
    return torch.load(path, map_location="cpu", weights_only=False)
