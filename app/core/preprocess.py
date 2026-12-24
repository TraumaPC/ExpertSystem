"""Preprocess a user-provided CT for DeepLung detector inference.

Supports the input formats already supported by the DeepLung/LUNA16 codebase:
- MetaImage: .mhd (+ .raw/.zraw)
- NRRD/NHDR: .nrrd/.nhdr
- NIfTI: .nii/.nii.gz
- DICOM: a directory containing *.dcm (or a single .dcm file)

The preprocessing intentionally mirrors `deeplung.data.preprocess.preprocess_series`:
- HU window [-1200, 600], scaled to uint8 0..255
- lung segmentation with LUNA16 segmentator (fallback to body mask if unavailable)
- dilated lung mask, outside filled with pad value 170
- resample to 1 mm isotropic
- crop to lung bounding box (+5 voxel margin)
- output metadata keeps origin/spacing/direction/extendbox/isflip/shape for
  mapping predictions back to world coordinates.

This module does NOT modify DeepLung source. It duplicates the small amount of
logic needed so ExpertSystem can preprocess arbitrary supported CT inputs.
"""
from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_dilation, generate_binary_structure, zoom
from skimage.morphology import convex_hull_image

from .config import LUNA_SEGMENTATION_DIR
from .mhd import parse_mhd_header, resolve_ct_selection

SUPPORTED_EXTENSIONS = (".mhd", ".raw", ".zraw", ".nrrd", ".nhdr", ".nii", ".nii.gz", ".dcm")


@dataclass
class PreparedCase:
    case_id: str
    source_path: str
    source_format: str
    temp_dir: str
    preprocessed_dir: str
    clean_path: str
    meta: dict[str, Any]


def is_supported_input(path: str | Path) -> bool:
    p = Path(path)
    if p.is_dir():
        return any(p.rglob("*.dcm"))
    name = p.name.lower()
    return name.endswith(SUPPORTED_EXTENSIONS)


def describe_supported_formats() -> str:
    return (
        "Поддерживаемые форматы: MetaImage (.mhd + .raw/.zraw). "
        "Можно выбрать .mhd, .raw или .zraw; для raw/zraw будет использован соответствующий .mhd."
    )


def _normalize_series_id(path: Path) -> str:
    name = path.name
    lower = name.lower()
    for ext in (".nii.gz", ".mhd", ".raw", ".zraw", ".nrrd", ".nhdr", ".nii", ".dcm"):
        if lower.endswith(ext):
            return name[: -len(ext)] or path.stem
    return path.stem

def _read_dicom_series(input_path: Path) -> sitk.Image:
    if input_path.is_dir():
        dicom_dir = input_path
    else:
        dicom_dir = input_path.parent
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(dicom_dir))
    if not series_ids:
        # Try reading as a single file.
        return sitk.ReadImage(str(input_path))
    # Pick the series with most files (common practical heuristic).
    best_files = []
    best_id = None
    for sid in series_ids:
        files = reader.GetGDCMSeriesFileNames(str(dicom_dir), sid)
        if len(files) > len(best_files):
            best_files = files
            best_id = sid
    if not best_files:
        raise ValueError(f"No readable DICOM series found in {dicom_dir}")
    reader.SetFileNames(best_files)
    image = reader.Execute()
    image.SetMetaData("seriesuid", str(best_id))
    return image


def read_image(input_path: str | Path, *, selected_mhd: str | Path | None = None) -> tuple[sitk.Image, str, Path]:
    """Read CT image and return (image, format_label, resolved_path).

    resolved_path is the actual .mhd path used for MetaImage inputs (possibly
    resolved from a selected .raw/.zraw).
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    lower = path.name.lower()
    if path.is_dir() or lower.endswith(".dcm"):
        image = _read_dicom_series(path)
        return image, "DICOM", path

    if lower.endswith((".raw", ".zraw")):
        header = resolve_ct_selection(path, selected_mhd=selected_mhd)
        resolved = header.mhd_path
        image = sitk.ReadImage(str(resolved))
        fmt = f"MetaImage ({path.suffix.lower()} + {resolved.name})"
        return image, fmt, resolved

    if lower.endswith(".mhd"):
        # Validate ElementDataFile before calling SimpleITK so the user gets
        # a clear message naming the missing .raw/.zraw file.
        header = resolve_ct_selection(path)
        resolved = header.mhd_path
        image = sitk.ReadImage(str(resolved))
        return image, "MetaImage (.mhd)", resolved

    image = sitk.ReadImage(str(path))
    if lower.endswith((".nrrd", ".nhdr")):
        fmt = "NRRD/NHDR"
    elif lower.endswith((".nii", ".nii.gz")):
        fmt = "NIfTI"
    else:
        fmt = path.suffix.lower().lstrip(".")
    return image, fmt, path

def deeplung_isflip(image: sitk.Image, mhd_path: str | Path | None = None) -> bool:
    """Return the DeepLung `isflip` flag.

    DeepLung's ``load_itk_image`` reads the ``TransformMatrix`` string from the
    .mhd header and sets ``isflip`` when any rounded element differs from the
    identity matrix. For non-MetaImage inputs there is no such text key, so we
    use the ITK direction matrix in (z,y,x) order.
    """
    if mhd_path is not None and Path(mhd_path).suffix.lower() == ".mhd":
        return parse_mhd_header(mhd_path).get("TransformMatrix") is not None and bool(
            np.any(
                np.round(
                    np.array(
                        [float(v) for v in parse_mhd_header(mhd_path)["TransformMatrix"].split()],
                        dtype=float,
                    ).reshape(3, 3)
                )
                != np.eye(3)
            )
        )
    transform = np.array(image.GetDirection(), dtype=float).reshape(3, 3)
    return bool(np.any(np.round(transform) != np.eye(3)))


def _sitk_to_numpy(
    image: sitk.Image, mhd_path: str | Path | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, np.ndarray]:
    array = sitk.GetArrayFromImage(image)  # z,y,x
    origin = np.array(list(reversed(image.GetOrigin())), dtype=np.float64)
    spacing = np.array(list(reversed(image.GetSpacing())), dtype=np.float64)
    direction = np.array(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    direction = direction[::-1, ::-1]
    isflip = deeplung_isflip(image, mhd_path)
    return array, origin, spacing, isflip, direction


def _find_luna_mask_path(uid: str, input_path: Path) -> Path | None:
    """Locate the official LUNA16 lung segmentation for a LUNA16 series."""
    if not LUNA_SEGMENTATION_DIR.is_dir():
        return None
    direct = LUNA_SEGMENTATION_DIR / f"{uid}.mhd"
    if direct.is_file():
        return direct
    # Some clusters keep segmentation under a subfolder named after the series.
    for candidate in LUNA_SEGMENTATION_DIR.glob(f"*/{uid}.mhd"):
        return candidate
    return None


def _load_luna_mask(
    mask_path: Path, image: sitk.Image, origin: np.ndarray, spacing: np.ndarray, isflip: bool
) -> tuple[np.ndarray, dict[str, Any]] | None:
    """Load and validate an official LUNA16 mask using DeepLung's checks."""
    mask_itk, _, _ = read_image(mask_path)
    mask_arr = sitk.GetArrayFromImage(mask_itk)
    mask_origin = np.array(list(reversed(mask_itk.GetOrigin())), dtype=np.float64)
    mask_spacing = np.array(list(reversed(mask_itk.GetSpacing())), dtype=np.float64)
    mask_flip = deeplung_isflip(mask_itk, mask_path)
    if mask_arr.shape != image.GetSize()[::-1]:
        return None
    if not np.allclose(spacing, mask_spacing, atol=1e-3):
        return None
    if not np.allclose(origin, mask_origin, atol=1e-3):
        return None
    if isflip != mask_flip:
        return None
    if (mask_arr == 3).sum() == 0 and (mask_arr == 4).sum() == 0:
        return None
    info = {
        "method": "LUNA16 official segmentation (seg-lungs-LUNA16)",
        "fallback": False,
        "mask_path": str(mask_path),
    }
    return mask_arr.astype(np.uint8), info


def lum_trans(img: np.ndarray, lungwin=(-1200.0, 600.0)) -> np.ndarray:
    newimg = (img - lungwin[0]) / (lungwin[1] - lungwin[0])
    newimg[newimg < 0] = 0
    newimg[newimg > 1] = 1
    return (newimg * 255).astype("uint8")


def resample(imgs: np.ndarray, spacing: np.ndarray, new_spacing, order=2):
    if len(imgs.shape) == 3:
        new_shape = np.round(imgs.shape * spacing / new_spacing)
        true_spacing = spacing * imgs.shape / new_shape
        resize_factor = new_shape / imgs.shape
        imgs = zoom(imgs, resize_factor, mode="nearest", order=order)
        return imgs, true_spacing
    raise ValueError("wrong shape")


def process_mask(mask: np.ndarray, dilation_iterations=10) -> np.ndarray:
    convex_mask = np.copy(mask)
    for i_layer in range(convex_mask.shape[0]):
        mask1 = np.ascontiguousarray(mask[i_layer])
        if np.sum(mask1) > 0:
            mask2 = convex_hull_image(mask1)
            if np.sum(mask2) > 1.5 * np.sum(mask1):
                mask2 = mask1
        else:
            mask2 = mask1
        convex_mask[i_layer] = mask2
    struct = generate_binary_structure(3, 1)
    return binary_dilation(convex_mask, structure=struct, iterations=dilation_iterations)


def _segment_lungs(image_sitk: sitk.Image) -> tuple[np.ndarray, dict[str, Any]]:
    """Return lung mask in z,y,x (uint8) and segmentation metadata."""
    info: dict[str, Any] = {"method": None, "fallback": False}
    # Try LUNA16 segmentator (same as original DeepLung preprocessing).
    try:
        from deeplung.data.luna16_segment_lung import segment_lung

        mask_sitk = segment_lung(image_sitk)
        mask = sitk.GetArrayFromImage(mask_sitk)
        # segment_lung returns 0/255-ish mask.
        mask = (mask > 0).astype(np.uint8)
        info["method"] = "deeplung.data.luna16_segment_lung.segment_lung"
        if mask.sum() == 0:
            raise ValueError("empty lung mask")
        # Map to LUNA mask labels expected by original code: use same mask for both lungs.
        return mask, info
    except Exception as exc:
        info["fallback"] = True
        info["fallback_reason"] = repr(exc)

    # Fallback: simple body threshold mask. Not equivalent to LUNA segmentation,
    # but keeps pipeline runnable for non-LUNA inputs. We mark this clearly.
    arr = sitk.GetArrayFromImage(image_sitk).astype(np.float32)
    # Body: above air; keep largest connected-ish region coarsely via threshold.
    body = arr > -500
    # remove obvious exterior air by selecting voxels within bounding hull per slice
    mask = np.zeros_like(body, dtype=np.uint8)
    for i in range(body.shape[0]):
        sl = body[i]
        if sl.any():
            mask[i] = convex_hull_image(sl).astype(np.uint8)
    if mask.sum() == 0:
        mask = body.astype(np.uint8)
    info["method"] = "fallback_body_threshold_convex_hull"
    return mask, info


def preprocess_image_to_deeplung_meta(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    target_spacing=(1.0, 1.0, 1.0),
    lung_window=(-1200.0, 600.0),
    pad_value=170,
    crop_margin=5,
    dilation_iterations=10,
    bone_threshold=210,
    case_id: str | None = None,
    selected_mhd: str | Path | None = None,
) -> dict[str, Any]:
    """Preprocess a CT image into DeepLung cache-like files and return meta."""
    t0 = time.time()
    input_path = Path(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_sitk, source_format, resolved_path = read_image(input_path, selected_mhd=selected_mhd)
    uid = case_id or _normalize_series_id(resolved_path if resolved_path.suffix.lower() == ".mhd" else input_path)

    image, origin, spacing, isflip, direction = _sitk_to_numpy(image_sitk, resolved_path)
    lung_mask = None
    seg_info: dict[str, Any] = {}
    mask_path = _find_luna_mask_path(uid, input_path) if input_path.suffix.lower() == ".mhd" else None
    if mask_path is not None:
        loaded = _load_luna_mask(mask_path, image_sitk, origin, spacing, isflip)
        if loaded is not None:
            lung_mask, seg_info = loaded
    if lung_mask is None:
        lung_mask, seg_info = _segment_lungs(image_sitk)

    if lung_mask.shape != image.shape:
        # Try to resample mask to image grid.
        lung_mask_sitk = sitk.GetImageFromArray(lung_mask.astype(np.uint8))
        lung_mask_sitk.CopyInformation(image_sitk)
        # If sizes differ, simple resize via numpy zoom as last resort.
        if lung_mask.shape != image.shape:
            zoom_factors = np.array(image.shape) / np.array(lung_mask.shape)
            lung_mask = zoom(lung_mask.astype(np.float32), zoom_factors, order=0) > 0.5
            lung_mask = lung_mask.astype(np.uint8)

    if isflip:
        image = image[:, ::-1, ::-1]
        lung_mask = lung_mask[:, ::-1, ::-1]

    # original code expects labels 3/4 for left/right lungs; accept binary mask too.
    if lung_mask.max() <= 1:
        m1 = lung_mask == 1
        m2 = np.zeros_like(m1)
    else:
        m1 = lung_mask == 3
        m2 = lung_mask == 4
        if not np.any(m1) and not np.any(m2):
            # some masks use 1/2
            m1 = lung_mask == 1
            m2 = lung_mask == 2
    if not np.any(m1) and not np.any(m2):
        # as final fallback use any nonzero
        m1 = lung_mask > 0
        m2 = np.zeros_like(m1)
    if not np.any(m1) and not np.any(m2):
        raise ValueError("Empty lung segmentation/mask; cannot preprocess scan")

    original_shape = np.asarray(image.shape, dtype=np.int64)
    resolution = np.asarray(target_spacing, dtype=np.float64)
    newshape = np.round(original_shape * spacing / resolution).astype("int")
    xx, yy, zz = np.where(m1 | m2)
    box = np.array([[np.min(xx), np.max(xx)], [np.min(yy), np.max(yy)], [np.min(zz), np.max(zz)]])
    box = box * np.expand_dims(spacing, 1) / np.expand_dims(resolution, 1)
    box = np.floor(box).astype("int")
    margin = int(crop_margin)
    extendbox = np.vstack([
        np.max([[0, 0, 0], box[:, 0] - margin], 0),
        np.min([newshape, box[:, 1] + 2 * margin], axis=0).T,
    ]).T.astype("int")
    if np.any(extendbox[:, 0] == extendbox[:, 1]):
        raise ValueError(f"Degenerate lung bounding box: {extendbox.tolist()}")

    dm1 = process_mask(m1.astype(np.uint8), dilation_iterations)
    dm2 = process_mask(m2.astype(np.uint8), dilation_iterations)
    dilated_mask = np.logical_or(dm1, dm2)
    extramask = np.logical_xor(dilated_mask, np.logical_or(m1, m2))

    sliceim = lum_trans(image, lung_window)
    sliceim = sliceim * dilated_mask + pad_value * (~dilated_mask)
    sliceim = sliceim.astype("uint8")
    bones = sliceim.astype(np.uint16) * extramask.astype(np.uint16) > bone_threshold
    sliceim[bones] = pad_value

    sliceim1, _ = resample(sliceim, spacing, resolution, order=1)
    sliceim2 = sliceim1[
        extendbox[0, 0]:extendbox[0, 1],
        extendbox[1, 0]:extendbox[1, 1],
        extendbox[2, 0]:extendbox[2, 1],
    ]
    if sliceim2.size == 0:
        raise ValueError("Empty crop after preprocessing")
    clean = sliceim2[np.newaxis, ...].astype("uint8")

    # Save cache-like files.
    paths = {
        "clean": out_dir / f"{uid}_clean.npy",
        "label": out_dir / f"{uid}_label.npy",
        "origin": out_dir / f"{uid}_origin.npy",
        "spacing": out_dir / f"{uid}_spacing.npy",
        "extendbox": out_dir / f"{uid}_extendbox.npy",
        "isflip": out_dir / f"{uid}_isflip.npy",
        "shape": out_dir / f"{uid}_shape.npy",
        "direction": out_dir / f"{uid}_direction.npy",
    }
    np.save(paths["clean"], clean)
    np.save(paths["label"], np.array([[0, 0, 0, 0]], dtype="float32"))
    np.save(paths["origin"], np.asarray(origin, dtype="float64"))
    np.save(paths["spacing"], np.asarray(spacing, dtype="float64"))
    np.save(paths["extendbox"], extendbox.astype(np.int64))
    np.save(paths["isflip"], np.asarray(isflip))
    np.save(paths["shape"], np.asarray(original_shape, dtype=np.int64))
    np.save(paths["direction"], np.asarray(direction, dtype=np.float64))

    meta = {
        "seriesuid": uid,
        "source_path": str(input_path),
        "resolved_mhd_path": str(resolved_path),
        "source_format": source_format,
        "clean": clean,  # in-memory for immediate inference
        "origin": np.asarray(origin, dtype=np.float64),
        "spacing": np.asarray(spacing, dtype=np.float64),
        "extendbox": extendbox.astype(np.int64),
        "isflip": bool(isflip),
        "original_shape": np.asarray(original_shape, dtype=np.int64),
        "direction": np.asarray(direction, dtype=np.float64),
        "labels": np.array([[0, 0, 0, 0]], dtype="float32"),
        "segmentation": seg_info,
        "preprocess_seconds": round(time.time() - t0, 3),
        "clean_shape": [int(v) for v in clean.shape],
        "saved_files": {k: str(v) for k, v in paths.items()},
    }
    return meta


def prepare_case(
    input_path: str | Path,
    workspace: str | Path | None = None,
    *,
    selected_mhd: str | Path | None = None,
) -> PreparedCase:
    input_path = Path(input_path)
    if workspace is None:
        td = tempfile.TemporaryDirectory(prefix="expertsystem_case_")
        base = Path(td.name)
        temp_dir = td.name
    else:
        base = Path(workspace)
        base.mkdir(parents=True, exist_ok=True)
        temp_dir = str(base)
        td = None
    # Use resolved mhd name for stable case id when user picked raw/zraw.
    resolved_for_name = input_path
    if input_path.suffix.lower() in {".raw", ".zraw"} and selected_mhd:
        resolved_for_name = Path(selected_mhd)
    elif input_path.suffix.lower() == ".mhd":
        resolved_for_name = input_path
    case_id = _normalize_series_id(resolved_for_name)
    pre_dir = base / "preprocessed"
    meta = preprocess_image_to_deeplung_meta(input_path, pre_dir, case_id=case_id, selected_mhd=selected_mhd)
    case = PreparedCase(
        case_id=case_id,
        source_path=str(input_path),
        source_format=meta["source_format"],
        temp_dir=temp_dir,
        preprocessed_dir=str(pre_dir),
        clean_path=str(pre_dir / f"{case_id}_clean.npy"),
        meta=meta,
    )
    # attach tempdir object to prevent GC removal when caller keeps case
    case._tempdir_obj = td  # type: ignore[attr-defined]
    return case
