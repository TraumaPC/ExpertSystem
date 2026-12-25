"""Отображение исходных КТ-срезов в лёгочном окне HU и разметка кандидатов.

Причина «чёрного среза» в исходной версии: массив КТ имеет тип int16 со
значениями в единицах HU (на реальных LUNA16-сканах медиана около −930 HU).
Прямая запись таких значений в 8-битное изображение без окнирования обрезает
все отрицательные значения в 0, поэтому срез становится чёрным. Ниже окно
задаётся в HU (по умолчанию уровень −600, ширина 1800, что соответствует
окну DeepLung [−1200, 600]) и регулируется пользователем.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRect, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap

from .config import DEFAULT_LUNG_WINDOW_LEVEL, DEFAULT_LUNG_WINDOW_WIDTH
from .deeplung_runner import world_to_original_voxel

PLANE_LABELS = {"axial": "Аксиальная", "coronal": "Корональная", "sagittal": "Сагиттальная"}
PLANE_AXIS = {"axial": 0, "coronal": 1, "sagittal": 2}
STATUS_COLORS = {
    "pending": "#ffd54f",   # не проверен — жёлтый
    "accepted": "#66bb6a",  # подтверждён — зелёный
    "rejected": "#ef5350",  # отклонён — красный
}
STATUS_LABELS = {
    "pending": "Не проверен",
    "accepted": "Подтверждён",
    "rejected": "Отклонён",
}


def window_hu_to_u8(slice_hu: np.ndarray, level: float, width: float) -> np.ndarray:
    """Преобразовать срез в HU в 8-битное изображение через окно/уровень."""
    low = float(level) - float(width) / 2.0
    high = float(level) + float(width) / 2.0
    if high <= low:
        raise ValueError("Ширина окна должна быть больше нуля.")
    scaled = (slice_hu.astype(np.float32) - low) / (high - low)
    return (np.clip(scaled, 0.0, 1.0) * 255).astype(np.uint8)


def plane_slice_2d(volume_zyx: np.ndarray, plane: str, index: int) -> np.ndarray:
    """Вернуть 2D-срез в исходных HU в ориентации для просмотра."""
    axis = PLANE_AXIS[plane]
    if not 0 <= index < volume_zyx.shape[axis]:
        raise IndexError(f"Срез {index} вне диапазона 0..{volume_zyx.shape[axis] - 1}")
    if plane == "axial":
        return volume_zyx[index, :, :]
    if plane == "coronal":
        return volume_zyx[:, index, :][::-1, :]  # сверху — верхние отделы
    return volume_zyx[:, :, index][::-1, :]      # сверху — верхние отделы


def voxel_to_display_xy(voxel_zyx: np.ndarray, plane: str, volume_shape: tuple[int, int, int]) -> tuple[float, float]:
    """Координаты (col, row) вокселя исходного КТ в 2D-срезе."""
    z, y, x = float(voxel_zyx[0]), float(voxel_zyx[1]), float(voxel_zyx[2])
    if plane == "axial":
        return x, y
    if plane == "coronal":
        return x, float(volume_shape[0] - 1) - z
    return y, float(volume_shape[0] - 1) - z


def _direction_zyx(meta: dict[str, Any]) -> np.ndarray:
    direction = np.asarray(meta.get("direction", np.eye(3)), dtype=np.float64)
    if direction.shape != (3, 3):
        return np.eye(3)
    return direction


def slice_world_center(meta: dict[str, Any], plane: str, index: int, shape: tuple[int, int, int]) -> np.ndarray:
    """Физический центр среза в (Z,Y,X) мм по origin/spacing/direction."""
    origin = np.asarray(meta["origin"], dtype=np.float64)
    spacing = np.asarray(meta["spacing"], dtype=np.float64)
    voxel = np.array([(shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0, (shape[2] - 1) / 2.0], dtype=np.float64)
    voxel[PLANE_AXIS[plane]] = float(index)
    return origin + _direction_zyx(meta) @ (voxel * spacing)


def candidate_diameter_mm(candidate: dict[str, Any]) -> float:
    """Радиус метки: сначала подтверждённый врачом размер, затем размер модели."""
    for key in ("physician_diameter_mm", "diameter_mm"):
        try:
            value = float(candidate.get(key))
        except (TypeError, ValueError):
            continue
        if np.isfinite(value) and value > 0:
            return value
    return 3.0


def candidate_intersects_slice(
    candidate: dict[str, Any], meta: dict[str, Any], plane: str, index: int, shape: tuple[int, int, int]
) -> bool:
    """Пересекает ли сфера кандидата плоскость выбранного среза.

    Учитываются origin, spacing, direction и радиус кандидата. Метка не
    показывается на срезе, который не пересекает область кандидата.
    """
    axis = PLANE_AXIS[plane]
    direction = _direction_zyx(meta)
    normal = direction[:, axis]
    norm = float(np.linalg.norm(normal))
    if norm == 0:
        return False
    normal = normal / norm
    try:
        world = np.array([float(candidate["coordZ"]), float(candidate["coordY"]), float(candidate["coordX"])])
    except (KeyError, TypeError, ValueError):
        return False
    if not np.all(np.isfinite(world)):
        return False
    diameter = candidate_diameter_mm(candidate)
    radius = max(diameter, 0.0) / 2.0
    spacing_mm = float(np.asarray(meta["spacing"], dtype=np.float64)[axis])
    plane_center = slice_world_center(meta, plane, index, shape)
    distance = abs(float(np.dot(world - plane_center, normal)))
    return distance <= radius + spacing_mm / 2.0


def candidate_slices(
    candidates: list[dict[str, Any]], meta: dict[str, Any], plane: str, shape: tuple[int, int, int]
) -> set[int]:
    """Множество индексов срезов, на которых есть хотя бы один кандидат."""
    result: set[int] = set()
    axis = PLANE_AXIS[plane]
    # Ищем только вокруг центра кандидата (радиус в вокселях + полсреза).
    spacing_mm = float(np.asarray(meta["spacing"], dtype=np.float64)[axis])
    for cand in candidates:
        try:
            world = np.array([float(cand["coordZ"]), float(cand["coordY"]), float(cand["coordX"])])
        except (KeyError, TypeError, ValueError):
            continue
        if not np.all(np.isfinite(world)):
            continue
        diameter = candidate_diameter_mm(cand)
        origin = np.asarray(meta["origin"], dtype=np.float64)
        direction = _direction_zyx(meta)
        voxel = (np.linalg.inv(direction) @ (world - origin)) / np.asarray(meta["spacing"], dtype=np.float64)
        if bool(meta.get("isflip", False)):
            original_shape = np.asarray(meta["original_shape"], dtype=np.float64)
            voxel[1] = original_shape[1] - voxel[1]
            voxel[2] = original_shape[2] - voxel[2]
        center = voxel[axis]
        radius_vox = (max(diameter, 0.0) / 2.0) / spacing_mm + 1.0
        lo = max(0, int(np.floor(center - radius_vox)))
        hi = min(shape[axis] - 1, int(np.ceil(center + radius_vox)))
        for idx in range(lo, hi + 1):
            if candidate_intersects_slice(cand, meta, plane, idx, shape):
                result.add(idx)
    return result


@dataclass
class Marker:
    candidate_id: str
    x: float
    y: float
    radius: float
    status: str


@dataclass
class SliceGeometry:
    """Геометрия отображения 2D-среза на холсте (для точного преобразования клика)."""

    offset_x: float
    offset_y: float
    px_scale_x: float
    px_scale_y: float
    pixmap_width: int
    pixmap_height: int
    width: int
    height: int


def compute_slice_geometry(
    volume_shape: tuple[int, int, int],
    plane: str,
    target_width: int,
    target_height: int,
) -> SliceGeometry:
    """Вычислить смещение и масштаб изображения среза на холсте."""
    axis = PLANE_AXIS[plane]
    in_plane = [i for i in range(3) if i != axis]
    h, w = int(volume_shape[in_plane[0]]), int(volume_shape[in_plane[1]])
    scale = min(max(1, target_width) / w, max(1, target_height) / h)
    disp_w, disp_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return SliceGeometry(
        offset_x=(target_width - disp_w) // 2,
        offset_y=(target_height - disp_h) // 2,
        px_scale_x=disp_w / w,
        px_scale_y=disp_h / h,
        pixmap_width=disp_w,
        pixmap_height=disp_h,
        width=max(1, target_width),
        height=max(1, target_height),
    )


def display_xy_to_voxel_zyx(
    display_x: float,
    display_y: float,
    geometry: SliceGeometry,
    plane: str,
    index: int,
    volume_shape: tuple[int, int, int],
) -> np.ndarray:
    """Обратное преобразование: точка на отображённом срезе -> воксель (z, y, x)."""
    col = (display_x - geometry.offset_x) / geometry.px_scale_x
    row = (display_y - geometry.offset_y) / geometry.px_scale_y
    axis = PLANE_AXIS[plane]
    voxel = np.zeros(3, dtype=np.float64)
    voxel[axis] = float(index)
    if plane == "axial":
        voxel[1], voxel[2] = row, col
    elif plane == "coronal":
        voxel[0], voxel[2] = float(volume_shape[0] - 1) - row, col
        voxel[1] = float(index)
    else:  # sagittal
        voxel[0], voxel[1] = float(volume_shape[0] - 1) - row, col
        voxel[2] = float(index)
    for i in range(3):
        voxel[i] = float(np.clip(voxel[i], 0, volume_shape[i] - 1))
    return voxel


def render_slice_pixmap(
    volume_zyx: np.ndarray,
    meta: dict[str, Any],
    candidates: list[dict[str, Any]],
    plane: str,
    index: int,
    level: float = DEFAULT_LUNG_WINDOW_LEVEL,
    width: float = DEFAULT_LUNG_WINDOW_WIDTH,
    target_width: int = 600,
    target_height: int = 600,
    show_markers: bool = True,
) -> tuple[QPixmap, list[Marker]]:
    """Сформировать QPixmap среза в лёгочном окне с отметками кандидатов."""
    slice_hu = plane_slice_2d(volume_zyx, plane, index)
    u8 = window_hu_to_u8(slice_hu, level, width)
    h, w = u8.shape
    rgb = np.repeat(u8[..., np.newaxis], 3, axis=2)
    image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()

    geom = compute_slice_geometry(volume_zyx.shape, plane, target_width, target_height)
    disp_w, disp_h = geom.pixmap_width, geom.pixmap_height
    pixmap = QPixmap.fromImage(image).scaled(disp_w, disp_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    offset_x, offset_y = geom.offset_x, geom.offset_y

    canvas = QPixmap(geom.width, geom.height)
    canvas.fill(QColor("#10141a"))
    painter = QPainter(canvas)
    painter.drawPixmap(int(offset_x), int(offset_y), pixmap)

    shape = volume_zyx.shape
    spacing = np.asarray(meta["spacing"], dtype=np.float64)
    # Масштаб по каждой оси с учётом сохраняющего пропорции масштабирования.
    px_scale_x = geom.px_scale_x
    px_scale_y = geom.px_scale_y
    markers: list[Marker] = []

    for cand in candidates:
        if not show_markers:
            continue
        if not candidate_intersects_slice(cand, meta, plane, index, shape):
            continue
        status = str(cand.get("review_status", "pending"))
        color = QColor(STATUS_COLORS.get(status, STATUS_COLORS["pending"]))
        try:
            world = np.array([float(cand["coordZ"]), float(cand["coordY"]), float(cand["coordX"])])
            if not np.all(np.isfinite(world)):
                continue
            diameter = candidate_diameter_mm(cand)
            voxel = world_to_original_voxel(world, meta)[0]
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
            continue
        col, row = voxel_to_display_xy(voxel, plane, shape)
        cx = offset_x + col * px_scale_x
        cy = offset_y + row * px_scale_y
        in_plane_axes = {"axial": (1, 2), "coronal": (0, 2), "sagittal": (0, 1)}[plane]
        in_plane_spacing = float(np.sqrt(spacing[in_plane_axes[0]] * spacing[in_plane_axes[1]]))
        radius_mm = max(diameter, 3.0) / 2.0
        radius_px = max(7.0, min(80.0, (radius_mm / in_plane_spacing) * px_scale_x))

        pen = QPen(color, 2)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QPointF(cx, cy), radius_px, radius_px)
        # Крестик в центре
        painter.drawLine(QPointF(cx - 3, cy), QPointF(cx + 3, cy))
        painter.drawLine(QPointF(cx, cy - 3), QPointF(cx, cy + 3))
        font = QFont()
        font.setPointSize(8)
        font.setBold(True)
        painter.setFont(font)
        label = str(cand.get("candidate_id", ""))
        painter.drawText(QRect(int(cx + radius_px + 2), int(cy - 9), 60, 16), Qt.AlignLeft | Qt.AlignVCenter, label)
        markers.append(Marker(label, cx, cy, max(radius_px, 10.0), status))

    painter.end()
    return canvas, markers


def default_hu_window_stats(slice_hu: np.ndarray) -> dict[str, float]:
    """Диагностика окнирования: доля чёрных пикселей и контраст."""
    u8 = window_hu_to_u8(slice_hu, DEFAULT_LUNG_WINDOW_LEVEL, DEFAULT_LUNG_WINDOW_WIDTH)
    return {
        "hu_median": float(np.median(slice_hu)),
        "display_mean": float(np.mean(u8)),
        "display_std": float(np.std(u8)),
        "black_fraction": float(np.mean(u8 == 0)),
    }
