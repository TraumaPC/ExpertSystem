"""Run DeepLung DPN-26 inference through the existing DeepLung codebase.

This module imports DeepLung modules from the local DeepLung project and uses
its real config/model/checkpoint/inference functions. No model outputs are
mocked.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .config import DEEPLUNG_CONFIG, DEEPLUNG_CHECKPOINT, DEEPLUNG_ROOT, DEFAULT_INFERENCE


@dataclass
class DeepLungArtifacts:
    config: dict[str, Any]
    model_config: dict[str, Any]
    net: torch.nn.Module
    get_pbb: Any
    device: torch.device
    checkpoint_path: Path
    checkpoint_meta: dict[str, Any]


def _ensure_deeplung_importable() -> None:
    root = str(DEEPLUNG_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Запрошен CUDA, но CUDA недоступна.")
    return device


def load_deeplung(
    *,
    config_path: Path = DEEPLUNG_CONFIG,
    checkpoint_path: Path = DEEPLUNG_CHECKPOINT,
    device: str | torch.device = "auto",
) -> DeepLungArtifacts:
    """Load real DeepLung model + checkpoint."""
    _ensure_deeplung_importable()
    from deeplung.models import get_model
    from deeplung.utils.checkpoint import load_checkpoint

    if not config_path.exists():
        raise FileNotFoundError(f"DeepLung config not found: {config_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"DeepLung checkpoint not found: {checkpoint_path}")

    config = _load_json(config_path)
    model_name = str(config.get("model", {}).get("name", "dpn26"))
    model_config, net, _criterion, get_pbb = get_model(model_name)
    data_cfg = config.get("data", {})
    if "crop_size" in data_cfg:
        model_config["crop_size"] = [int(v) for v in data_cfg["crop_size"]]
    model_config["pad_value"] = int(data_cfg.get("pad_value", model_config.get("pad_value", 170)))

    dev = resolve_device(device) if isinstance(device, str) else device
    checkpoint = load_checkpoint(str(checkpoint_path), dev, net=net)
    net.to(dev)
    net.eval()

    meta = {
        "model_name": model_name,
        "checkpoint": str(checkpoint_path),
        "config": str(config_path),
        "device": str(dev),
    }
    if isinstance(checkpoint, dict):
        for key in ("epoch", "best_metric", "best_epoch", "model"):
            if key in checkpoint:
                meta[key] = checkpoint[key]
    return DeepLungArtifacts(
        config=config,
        model_config=model_config,
        net=net,
        get_pbb=get_pbb,
        device=dev,
        checkpoint_path=checkpoint_path,
        checkpoint_meta=meta,
    )


_UNSET = object()


def run_inference(
    artifacts: DeepLungArtifacts,
    meta: dict[str, Any],
    *,
    side_len: int | None | object = _UNSET,
    margin: int | None | object = _UNSET,
    det_thresh: float | None | object = _UNSET,
    nms_threshold: float | None | object = _UNSET,
    min_diameter: float | None | object = _UNSET,
    max_candidates: int | None | object = _UNSET,
    batch_size: int | None | object = _UNSET,
    amp: bool | None | object = _UNSET,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run real DeepLung sliding-window inference on a prepared volume meta."""
    _ensure_deeplung_importable()
    from deeplung.inference import predict_volume

    cfg = dict(DEFAULT_INFERENCE)
    cfg.update({k: v for k, v in (artifacts.config.get("inference") or {}).items() if v is not None})
    # caller overrides
    overrides = {
        "side_len": side_len,
        "margin": margin,
        "det_thresh": det_thresh,
        "nms_threshold": nms_threshold,
        "min_diameter": min_diameter,
        "max_candidates": max_candidates,
        "batch_size": batch_size,
        "amp": amp,
    }
    for k, v in overrides.items():
        if v is not _UNSET:
            cfg[k] = v

    detections, timing = predict_volume(
        artifacts.net,
        artifacts.get_pbb,
        artifacts.model_config,
        meta,
        artifacts.device,
        side_len=int(cfg["side_len"]),
        margin=int(cfg["margin"]),
        batch_size=int(cfg["batch_size"]),
        amp=bool(cfg["amp"]) and artifacts.device.type == "cuda",
        det_thresh=float(cfg["det_thresh"]),
        nms_threshold=float(cfg["nms_threshold"]),
        min_diameter=float(cfg["min_diameter"]),
        max_candidates=int(cfg["max_candidates"]) if cfg.get("max_candidates") is not None else None,
    )

    # Normalize/annotate columns for UI.
    if not len(detections):
        detections = pd.DataFrame(
            columns=["seriesuid", "coordX", "coordY", "coordZ", "probability", "diameter_mm"]
        )
    detections = detections.copy()
    detections.insert(0, "candidate_id", [f"c{i+1}" for i in range(len(detections))])
    detections["score"] = detections["probability"].astype(float)
    detections["model_label"] = "DPN-26 (DeepLung), score модели (не вероятность рака)"
    detections["review_status"] = "pending"
    detections["physician_diameter_mm"] = detections["diameter_mm"].astype(float)
    detections["physician_comment"] = ""

    # Add voxel coords in the preprocessed crop for visualization.
    voxels = world_to_crop_voxel(detections, meta)
    for col in ("z_voxel", "y_voxel", "x_voxel"):
        detections[col] = voxels[col]

    run_info = {
        "inference_params": cfg,
        "timing": timing,
        "checkpoint": artifacts.checkpoint_meta,
        "num_candidates": int(len(detections)),
        "notes": [
            "Score — выход модели/постобработки DeepLung (sigmoid от raw score после детекции).",
            "Score НЕ является вероятностью рака и НЕ является диагнозом.",
            "Координаты пересчитаны из crop-вокселей в world/mm по метаданным предобработки DeepLung.",
        ],
    }
    return detections, run_info


def world_to_original_voxel(
    world_zyx: np.ndarray, meta: dict[str, Any]
) -> np.ndarray:
    """Map world (Z,Y,X) mm to original CT array indices (z,y,x) for display.

    Exact inverse of ``origin + (voxel * spacing) @ direction.T`` from DeepLung
    ``detections_to_dataframe``. DeepLung already compensates for the ``isflip``
    array flip before computing world coordinates, so this result directly
    indexes the array of the unmodified input CT (``GetArrayFromImage``).
    """
    spacing = np.asarray(meta["spacing"], dtype=np.float64)
    origin = np.asarray(meta["origin"], dtype=np.float64)
    direction = np.asarray(meta.get("direction", np.eye(3)), dtype=np.float64)
    world_zyx = np.atleast_2d(np.asarray(world_zyx, dtype=np.float64))
    voxel_spacing = (world_zyx - origin.reshape(1, 3)) @ np.linalg.inv(direction.T)
    return voxel_spacing / spacing.reshape(1, 3)


def world_to_flipped_voxel(
    world_zyx: np.ndarray, meta: dict[str, Any]
) -> np.ndarray:
    """World (Z,Y,X) mm -> voxel index in the (possibly flipped) preprocessed array."""
    voxel_original = world_to_original_voxel(world_zyx, meta)
    if bool(meta.get("isflip", False)):
        original_shape = np.asarray(meta["original_shape"], dtype=np.float64)
        voxel_flipped = voxel_original.copy()
        voxel_flipped[:, 1] = original_shape[1] - voxel_original[:, 1]
        voxel_flipped[:, 2] = original_shape[2] - voxel_original[:, 2]
        return voxel_flipped
    return voxel_original


def world_to_crop_voxel(detections: pd.DataFrame, meta: dict[str, Any]) -> pd.DataFrame:
    """Exact inverse of DeepLung ``detections_to_dataframe``: world mm -> crop voxel."""
    if detections is None or len(detections) == 0:
        return pd.DataFrame(columns=["z_voxel", "y_voxel", "x_voxel"])
    extendbox = np.asarray(meta["extendbox"], dtype=np.float64)
    spacing = np.asarray(meta["spacing"], dtype=np.float64)
    world_zyx = detections[["coordZ", "coordY", "coordX"]].to_numpy(dtype=np.float64)
    voxel_flipped = world_to_flipped_voxel(world_zyx, meta)
    crop = voxel_flipped * spacing.reshape(1, 3) - extendbox[:, 0].reshape(1, 3)
    return pd.DataFrame(
        {
            "z_voxel": crop[:, 0],
            "y_voxel": crop[:, 1],
            "x_voxel": crop[:, 2],
        }
    )
