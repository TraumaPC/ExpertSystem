"""MetaImage (.mhd) header parsing and data-file resolution.

The desktop interface works with .mhd files only (first version). The binary
volume path is taken from the ``ElementDataFile`` key of the header, exactly as
SimpleITK/ITK reads it. If that file is absent or unreadable, a clear Russian
message names the expected file.

``deeplung_isflip`` reproduces ``deeplung.data.preprocess.load_itk_image``:
DeepLung decides the flip from the ``TransformMatrix`` text key, not from the
ITK direction matrix. Keeping the same flag is required for world-coordinate
parity with DeepLung.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

IDENTITY_TM = np.array([1, 0, 0, 0, 1, 0, 0, 0, 1], dtype=float)


@dataclass
class MhdHeader:
    mhd_path: Path
    data_file_name: str
    data_path: Path
    transform_matrix: np.ndarray
    isflip: bool
    origin_xyz: np.ndarray | None
    spacing_xyz: np.ndarray | None
    dim_size_xyz: np.ndarray | None
    element_type: str
    compressed: bool
    header: dict[str, str]


def parse_mhd_header(mhd_path: str | Path) -> dict[str, str]:
    path = Path(mhd_path)
    if path.suffix.lower() != ".mhd":
        raise ValueError("Выберите файл формата MetaImage (.mhd).")
    if not path.exists():
        raise FileNotFoundError(f"Файл .mhd не найден: {path}")
    if not path.is_file():
        raise ValueError(f"Указанный путь не является файлом .mhd: {path}")

    result: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise ValueError(f"Не удалось прочитать заголовок .mhd: {exc}") from exc
    for line in lines:
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        # Strip optional trailing comments.
        if key:
            result[key] = value
    return result


def _parse_floats(value: str | None, count: int) -> np.ndarray | None:
    if not value:
        return None
    try:
        arr = np.array([float(v) for v in value.split()], dtype=float)
    except ValueError:
        return None
    return arr if arr.size == count else None


def _parse_ints(value: str | None, count: int) -> np.ndarray | None:
    if not value:
        return None
    try:
        arr = np.array([int(float(v)) for v in value.split()], dtype=int)
    except ValueError:
        return None
    return arr if arr.size == count else None


def resolve_mhd_data_file(mhd_path: str | Path) -> MhdHeader:
    """Resolve ``ElementDataFile`` and verify that the binary file is available.

    Raises FileNotFoundError with the expected file name when missing.
    """
    path = Path(mhd_path)
    header = parse_mhd_header(path)
    data_name = header.get("ElementDataFile", "").strip()
    if not data_name:
        raise ValueError(
            f"В заголовке {path.name} не указан ElementDataFile — невозможно найти файл данных КТ."
        )

    data_ref = Path(data_name.replace("\\", "/"))
    if data_ref.is_absolute():
        candidates = [data_ref]
    else:
        candidates = [path.parent / data_ref, path.parent / data_ref.name]

    data_path = next((p for p in candidates if p.is_file()), None)
    if data_path is None:
        expected = candidates[0]
        expected_rel = data_ref.name if data_ref.is_absolute() else str(Path(data_ref.name))
        raise FileNotFoundError(
            f"Для файла «{path.name}» ожидается файл данных «{expected_rel}» "
            f"в папке «{path.parent}» (путь из ElementDataFile: «{data_name}»), "
            f"но он не найден или недоступен. Проверьте, что {expected.name} лежит рядом с .mhd."
        )

    tm = _parse_floats(header.get("TransformMatrix"), 9)
    if tm is None:
        tm = IDENTITY_TM.copy()
    # Exact DeepLung/LUNA16 heuristic from load_itk_image().
    isflip = bool(np.any(np.round(tm.reshape(3, 3)) != IDENTITY_TM.reshape(3, 3)))

    compressed = header.get("CompressedData", "False").strip().lower() in ("true", "1", "yes")
    return MhdHeader(
        mhd_path=path,
        data_file_name=data_ref.name,
        data_path=data_path,
        transform_matrix=tm.reshape(3, 3),
        isflip=isflip,
        origin_xyz=_parse_floats(header.get("Offset"), 3),
        spacing_xyz=_parse_floats(header.get("ElementSpacing"), 3),
        dim_size_xyz=_parse_ints(header.get("DimSize"), 3),
        element_type=header.get("ElementType", ""),
        compressed=compressed,
        header=header,
    )
