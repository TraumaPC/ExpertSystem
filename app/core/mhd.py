from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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
        raise ValueError("Выберите файл формата MetaImage (.mhd) или выберите .raw/.zraw рядом с ним.")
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


def _candidate_data_paths(mhd_path: Path, data_name: str) -> list[Path]:
    data_ref = Path(data_name.replace("\\", "/"))
    if data_ref.is_absolute():
        return [data_ref]
    return [mhd_path.parent / data_ref, mhd_path.parent / data_ref.name]


def resolve_mhd_data_file(mhd_path: str | Path) -> MhdHeader:
    """Resolve ``ElementDataFile`` and verify that the binary file is available."""
    path = Path(mhd_path)
    header = parse_mhd_header(path)
    data_name = header.get("ElementDataFile", "").strip()
    if not data_name:
        raise ValueError(
            f"В заголовке {path.name} не указан ElementDataFile — невозможно найти файл данных КТ."
        )

    candidates = _candidate_data_paths(path, data_name)
    data_path = next((p for p in candidates if p.is_file()), None)
    if data_path is None:
        expected = candidates[0]
        expected_rel = Path(data_name.replace("\\", "/")).name
        raise FileNotFoundError(
            f"Для файла «{path.name}» требуется файл данных «{expected_rel}» "
            f"в папке «{path.parent}» (путь из ElementDataFile: «{data_name}»), "
            f"но он не найден или недоступен. Убедитесь, что {expected.name} лежит рядом с .mhd."
        )

    tm = _parse_floats(header.get("TransformMatrix"), 9)
    if tm is None:
        tm = IDENTITY_TM.copy()
    isflip = bool(np.any(np.round(tm.reshape(3, 3)) != IDENTITY_TM.reshape(3, 3)))

    compressed = header.get("CompressedData", "False").strip().lower() in ("true", "1", "yes")
    return MhdHeader(
        mhd_path=path,
        data_file_name=Path(data_name.replace('\\', '/')).name,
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


class MhdResolutionError(ValueError):
    """Base error for resolving a CT selection to a readable .mhd."""


class MissingMhdForDataError(MhdResolutionError):
    def __init__(self, data_path: Path):
        self.data_path = Path(data_path)
        super().__init__(
            f"Для файла данных «{self.data_path.name}» не найден подходящий заголовок .mhd "
            f"в папке «{self.data_path.parent}». Выберите файл .mhd вручную: он содержит размеры, "
            f"тип пикселей и геометрию исследования, без которых .raw/.zraw нельзя открыть как КТ."
        )


class AmbiguousMhdForDataError(MhdResolutionError):
    def __init__(self, data_path: Path, candidates: list[Path]):
        self.data_path = Path(data_path)
        self.candidates = list(candidates)
        names = ", ".join(p.name for p in self.candidates[:6])
        if len(self.candidates) > 6:
            names += ", ..."
        super().__init__(
            f"Для файла данных «{self.data_path.name}» найдено несколько подходящих заголовков .mhd: {names}. "
            f"Выберите нужный файл .mhd вручную."
        )


def _matches_data_file(mhd_path: Path, data_path: Path) -> bool:
    try:
        header = parse_mhd_header(mhd_path)
    except Exception:
        return False
    data_name = header.get("ElementDataFile", "").strip()
    if not data_name:
        return False
    for candidate in _candidate_data_paths(mhd_path, data_name):
        try:
            if candidate.resolve() == data_path.resolve():
                return True
        except OSError:
            if candidate.name.lower() == data_path.name.lower() and candidate.parent == data_path.parent:
                return True
    # Fallback: same stem is common but not sufficient alone; only accept when ElementDataFile basename matches.
    return Path(data_name.replace('\\', '/')).name.lower() == data_path.name.lower()


def find_mhd_candidates_for_data(data_path: str | Path) -> list[Path]:
    data = Path(data_path)
    if not data.exists() or not data.is_file():
        raise FileNotFoundError(f"Файл данных КТ не найден: {data}")
    if data.suffix.lower() not in {".raw", ".zraw"}:
        raise ValueError("Автопоиск заголовка поддерживается только для файлов .raw и .zraw.")

    folder = data.parent
    same_stem = sorted(folder.glob(data.stem + ".mhd")) + sorted(folder.glob(data.stem + ".MHD"))
    candidates: list[Path] = []
    seen: set[str] = set()
    for p in [*same_stem, *sorted(folder.glob("*.mhd")), *sorted(folder.glob("*.MHD"))]:
        key = str(p.resolve()).lower() if p.exists() else str(p).lower()
        if key in seen:
            continue
        seen.add(key)
        if _matches_data_file(p, data):
            candidates.append(p)
    return candidates


def resolve_ct_selection(path: str | Path, *, selected_mhd: str | Path | None = None) -> MhdHeader:
    """Resolve a user-selected .mhd/.raw/.zraw into a readable MHD+data pair.

    For .raw/.zraw, a matching .mhd is required because raw voxel files do not
    contain image size, pixel type, spacing/origin, or compression metadata.
    """
    selected = Path(path)
    suffix = selected.suffix.lower()

    if suffix == ".mhd":
        return resolve_mhd_data_file(selected)

    if suffix in {".raw", ".zraw"}:
        if selected_mhd is not None:
            header = resolve_mhd_data_file(selected_mhd)
            data_matches = False
            for candidate in _candidate_data_paths(header.mhd_path, header.data_file_name):
                try:
                    data_matches = candidate.resolve() == selected.resolve()
                except OSError:
                    data_matches = candidate.name.lower() == selected.name.lower() and candidate.parent == selected.parent
                if data_matches:
                    break
            if not data_matches:
                raise MhdResolutionError(
                    f"Выбранный заголовок «{header.mhd_path.name}» ссылается на «{header.data_file_name}», "
                    f"а не на «{selected.name}». Выберите подходящий файл .mhd."
                )
            return header

        candidates = find_mhd_candidates_for_data(selected)
        if not candidates:
            raise MissingMhdForDataError(selected)
        if len(candidates) > 1:
            raise AmbiguousMhdForDataError(selected, candidates)
        return resolve_mhd_data_file(candidates[0])

    raise ValueError("Поддерживаются только файлы .mhd, .raw и .zraw.")
