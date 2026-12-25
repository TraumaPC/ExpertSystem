"""Графическое приложение Windows (PySide6) для модуля экспертной системы."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStyle,
    QStyleOptionSlider,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.core.analysis_worker import AnalysisWorker
from app.core.config import (
    DEFAULT_INFERENCE,
    DEFAULT_LUNG_WINDOW_LEVEL,
    DEFAULT_LUNG_WINDOW_WIDTH,
    DISCLAIMER,
)
from app.core.deeplung_runner import world_to_original_voxel
from app.core.fleischner import (
    CARD_FIELD_LABEL,
    RU_FIELD_LABEL,
    evaluate_study,
    localize_rule_result,
)
from app.core.mhd import (
    AmbiguousMhdForDataError,
    MissingMhdForDataError,
    MhdResolutionError,
    find_mhd_candidates_for_data,
    resolve_ct_selection,
)
from app.core.report import build_report_payload, build_report_pdf
from app.core.viewer import (
    candidate_slices,
    compute_slice_geometry,
    default_hu_window_stats,
    display_xy_to_voxel_zyx,
    Marker,
    PLANE_AXIS,
    PLANE_LABELS,
    render_slice_pixmap,
    SliceGeometry,
    STATUS_COLORS,
    STATUS_LABELS,
)

STATUS_OPTIONS = ["Не проверен", "Подтверждён", "Отклонён"]
STATUS_KEYS = ["pending", "accepted", "rejected"]
SOURCE_DPN26 = "DPN-26 (DeepLung)"
SOURCE_PHYSICIAN = "Добавлен врачом"
NODULE_TYPE_OPTIONS = [("Не указано", None), ("Солидный", "solid"), ("Субсолидный", "subsolid")]
SUBSOLID_OPTIONS = [
    ("Не указано", None),
    ("Чистое матовое стекло", "ground_glass"),
    ("Частично солидный", "part_solid"),
]
RISK_OPTIONS = [("Не указано", None), ("Низкий", "low"), ("Высокий", "high")]
LIMITATIONS = [
    "Исследовательский прототип; не является клиническим диагнозом или системой поддержки.",
    "Модель обучена на LUNA16; обобщаемость на другие данные не гарантирована.",
    "Экспертный модуль покрывает только 11 правил детального LNDB Fleischner v1 (2017).",
    "Не покрыты: пациенты с фиброзом/иммунодефицитом/известным раком лёгких, перигиссуральные/плевральные узлы и скрининг.",
    "При нескольких узелках определяющий (наиболее подозрительный) узелок указывает врач; автоматический выбор по диаметру или оценке DPN-26 не применяется.",
    "Терминология, порог и рекомендации требуют проверки врачом.",
]

SETTINGS_ORG = "ExpertSystem"
SETTINGS_APP = "LungNoduleDesktop"

LIGHT_THEME = {
    "name": "light",
    "bg": "#EAF4FB",
    "panel": "#FFFFFF",
    "panel_alt": "#F7FBFF",
    "text": "#16324A",
    "muted": "#4B647A",
    "border": "#B9D3E8",
    "input_bg": "#FFFFFF",
    "input_border": "#9FC0DD",
    "button_bg": "#25567B",
    "button_text": "#FFFFFF",
    "button_hover": "#033E6B",
    "button_pressed": "#033E6B",
    "button_disabled_bg": "#D7E4EF",
    "button_disabled_text": "#6F8294",
    "accent": "#0B61A4",
    "accent_soft": "#DCEFFB",
    "link": "#0B61A4",
    "warn_bg": "#FFF4DE",
    "warn_border": "#FFAD40",
    "warn_text": "#7A4300",
    "danger": "#B42318",
    "success": "#1F6A45",
    "table_header": "#E6F1FA",
    "selection": "#CFE7F8",
    "slider_groove": "#C7DBEA",
    "selection_bg": "#25567B",
    "selection_text": "#FFFFFF",
}

DARK_THEME = {
    "name": "dark",
    "bg": "#1A1F26",
    "panel": "#232A33",
    "panel_alt": "#2A323D",
    "text": "#E8EEF5",
    "muted": "#B9C6D3",
    "border": "#44505E",
    "input_bg": "#1D232B",
    "input_border": "#5A6A7B",
    "button_bg": "#25567B",
    "button_text": "#FFFFFF",
    "button_hover": "#3A7AAE",
    "button_pressed": "#033E6B",
    "button_disabled_bg": "#3A434E",
    "button_disabled_text": "#98A5B2",
    "accent": "#3F92D2",
    "accent_soft": "#31485D",
    "link": "#7FC0FF",
    "warn_bg": "#4A3A22",
    "warn_border": "#FFAD40",
    "warn_text": "#FFD28A",
    "danger": "#FF8A80",
    "success": "#8FD3A8",
    "table_header": "#2F3945",
    "selection": "#3A5D7A",
    "slider_groove": "#596575",
    "selection_bg": "#3F92D2",
    "selection_text": "#FFFFFF",
}


def build_stylesheet(theme: dict[str, str]) -> str:
    return f"""
    QWidget {{
        background-color: {theme['bg']};
        color: {theme['text']};
        font-size: 12px;
    }}
    QMainWindow, QDialog {{
        background-color: {theme['bg']};
    }}
    QGroupBox {{
        background-color: {theme['panel']};
        border: 1px solid {theme['border']};
        border-radius: 6px;
        margin-top: 10px;
        padding: 10px 8px 8px 8px;
        font-weight: 600;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 10px;
        padding: 0 4px;
        color: {theme['text']};
    }}
    QLabel {{
        background: transparent;
    }}
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTableWidget {{
        background-color: {theme['input_bg']};
        color: {theme['text']};
        border: 1px solid {theme['input_border']};
        border-radius: 4px;
        padding: 4px;
        selection-background-color: {theme['selection_bg']};
        selection-color: {theme['selection_text']};
    }}
    QLineEdit, QAbstractSpinBox {{
        selection-background-color: {theme['selection_bg']};
        selection-color: {theme['selection_text']};
    }}
    QPlainTextEdit {{
        padding: 6px;
    }}
    QTableWidget {{
        gridline-color: {theme['border']};
        alternate-background-color: {theme['panel_alt']};
    }}
    QHeaderView::section {{
        background-color: {theme['table_header']};
        color: {theme['text']};
        border: 1px solid {theme['border']};
        padding: 4px;
        font-weight: 600;
    }}
    QPushButton {{
        background-color: {theme['button_bg']};
        color: {theme['button_text']};
        border: 1px solid {theme['button_bg']};
        border-radius: 4px;
        padding: 6px 10px;
        font-weight: 600;
        min-height: 18px;
    }}
    QPushButton:hover {{
        background-color: {theme['button_hover']};
        border-color: {theme['button_hover']};
    }}
    QPushButton:pressed {{
        background-color: {theme['button_pressed']};
    }}
    QPushButton:disabled {{
        background-color: {theme['button_disabled_bg']};
        color: {theme['button_disabled_text']};
        border-color: {theme['button_disabled_bg']};
    }}
    QPushButton#secondary, QToolButton {{
        background-color: {theme['panel']};
        color: {theme['text']};
        border: 1px solid {theme['input_border']};
    }}
    QPushButton#secondary:hover, QToolButton:hover {{
        background-color: {theme['accent_soft']};
        border-color: {theme['accent']};
    }}
    QToolButton {{
        border-radius: 4px;
        padding: 5px 8px;
        font-weight: 600;
    }}
    QProgressBar {{
        border: 1px solid {theme['border']};
        border-radius: 4px;
        background: {theme['panel_alt']};
        text-align: center;
        min-height: 16px;
    }}
    QProgressBar::chunk {{
        background-color: {theme['accent']};
        border-radius: 3px;
    }}
    QSlider::groove:horizontal {{
        border: 1px solid {theme['border']};
        height: 6px;
        background: {theme['slider_groove']};
        border-radius: 3px;
    }}
    QSlider::handle:horizontal {{
        background: {theme['accent']};
        border: 1px solid {theme['accent']};
        width: 14px;
        margin: -5px 0;
        border-radius: 7px;
    }}
    QCheckBox {{
        spacing: 6px;
    }}
    QCheckBox::indicator {{
        width: 14px;
        height: 14px;
    }}
    QStatusBar {{
        background: {theme['panel']};
        color: {theme['muted']};
        border-top: 1px solid {theme['border']};
    }}
    QScrollArea {{
        border: none;
        background: transparent;
    }}
    QLabel#muted {{
        color: {theme['muted']};
        background: transparent;
    }}
    """
class CandidateSlider(QSlider):
    """Ползунок среза с постоянными отметками срезов с кандидатами."""

    def __init__(self, parent=None) -> None:
        super().__init__(Qt.Horizontal, parent)
        self._candidate_slices: set[int] = set()
        self.setMinimumHeight(26)

    def set_candidate_slices(self, slices: set[int]) -> None:
        self._candidate_slices = set(slices)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if not self._candidate_slices or self.maximum() <= self.minimum():
            return
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        groove = self.style().subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderGroove, self)
        painter = QPainter(self)
        pen = QPen(QColor("#f5b041"), 3)
        painter.setPen(pen)
        span = max(1, groove.width() - 12)
        for value in sorted(self._candidate_slices):
            x = groove.left() + 6 + QStyle.sliderValueFromPosition(
                self.minimum(), self.maximum(), value - self.minimum(), span
            )
            painter.drawLine(int(x), groove.top() + 1, int(x), groove.bottom() - 1)
        painter.end()


class ClickableSliceLabel(QLabel):
    """Отображение среза: клик по метке кандидата или выбор точки нового узелка."""

    marker_clicked = Signal(str)
    slice_clicked = Signal(float, float)
    wheel_delta = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.markers: list[Marker] = []
        self.point_picking = False
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(360, 360)
        self.setStyleSheet("background-color: #10141a; color: #FFFFFF; border: 1px solid #44505E; border-radius: 4px;")
        self.setFocusPolicy(Qt.StrongFocus)

    def set_point_picking(self, enabled: bool) -> None:
        self.point_picking = bool(enabled)
        self.setCursor(Qt.CursorShape.CrossCursor if self.point_picking else Qt.CursorShape.ArrowCursor)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        pos = event.position().toPoint()
        if self.point_picking:
            self.slice_clicked.emit(float(pos.x()), float(pos.y()))
            super().mousePressEvent(event)
            return
        best: Marker | None = None
        best_dist = float("inf")
        for marker in self.markers:
            dist = float(np.hypot(pos.x() - marker.x, pos.y() - marker.y))
            if dist <= marker.radius + 8 and dist < best_dist:
                best, best_dist = marker, dist
        if best is not None:
            self.marker_clicked.emit(best.candidate_id)
        super().mousePressEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.pixelDelta().y()
        if delta > 0:
            self.wheel_delta.emit(1)
        elif delta < 0:
            self.wheel_delta.emit(-1)
        event.accept()


class CollapsibleBox(QGroupBox):
    """Сворачиваемый раздел настроек."""

    def __init__(self, title: str, parent=None) -> None:
        super().__init__(title, parent)
        self.setCheckable(True)
        self.setChecked(False)
        self._content = QWidget(self)
        self._layout = QVBoxLayout(self._content)
        self._layout.setContentsMargins(6, 4, 6, 6)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 4, 8, 6)
        outer.addWidget(self._content)
        self.toggled.connect(self._on_toggled)
        self._on_toggled(False)

    def content_layout(self) -> QVBoxLayout:
        return self._layout

    def _on_toggled(self, checked: bool) -> None:
        self._content.setVisible(checked)
        self.setMaximumHeight(16777215 if checked else 30)
        self.updateGeometry()


class ExpertComboBox(QComboBox):
    """Выпадающий список с русскими подписями и внутренними кодами."""

    def __init__(self, items: list[tuple[str, str | None]], parent=None) -> None:
        super().__init__(parent)
        self._codes: list[str | None] = []
        self.set_items(items)

    def set_items(self, items: list[tuple[str, str | None]]) -> None:
        self.blockSignals(True)
        self.clear()
        for label, _code in items:
            self.addItem(label)
        self._codes = [code for _label, code in items]
        self.blockSignals(False)

    def current_code(self) -> str | None:
        return self._codes[self.currentIndex()]

    def set_current_code(self, code: str | None) -> None:
        if code in self._codes:
            self.setCurrentIndex(self._codes.index(code))
        else:
            self.setCurrentIndex(0)


class ExpertSpinBox(QSpinBox):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setRange(0, 120)
        self.setSpecialValueText("Не указан")
        self.setValue(0)


class SizeSpinBox(QDoubleSpinBox):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setRange(0.0, 200.0)
        self.setDecimals(2)
        self.setSingleStep(0.1)
        self.setSpecialValueText("Не указан")
        self.setValue(0.0)



class FullscreenViewerDialog(QDialog):
    def __init__(self, owner: "DesktopWindow") -> None:
        super().__init__(owner)
        self.owner = owner
        self.setWindowTitle("Просмотр КТ — во весь экран")
        self.setModal(False)
        self.setWindowFlags(Qt.Window | Qt.WindowMinMaxButtonsHint | Qt.WindowCloseButtonHint | Qt.WindowTitleHint)
        self.resize(1400, 900)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(8)
        top.addWidget(QLabel("Плоскость:"))
        self.combo_plane = QComboBox()
        for key, label in PLANE_LABELS.items():
            self.combo_plane.addItem(label, key)
        self.combo_plane.currentIndexChanged.connect(self._on_plane_changed)
        top.addWidget(self.combo_plane)

        top.addWidget(QLabel("Окно (HU):"))
        self.spin_width = QSpinBox()
        self.spin_width.setRange(200, 4000)
        self.spin_width.setSingleStep(100)
        self.spin_width.valueChanged.connect(self._on_window_changed)
        top.addWidget(self.spin_width)

        top.addWidget(QLabel("Уровень (HU):"))
        self.spin_level = QSpinBox()
        self.spin_level.setRange(-1500, 500)
        self.spin_level.setSingleStep(50)
        self.spin_level.valueChanged.connect(self._on_window_changed)
        top.addWidget(self.spin_level)

        self.btn_reset_window = QPushButton("Сбросить окно")
        self.btn_reset_window.setObjectName("secondary")
        self.btn_reset_window.clicked.connect(self.owner._reset_window)
        top.addWidget(self.btn_reset_window)

        self.btn_toggle_markers = QPushButton("Скрыть метки")
        self.btn_toggle_markers.setObjectName("secondary")
        self.btn_toggle_markers.setCheckable(True)
        self.btn_toggle_markers.setMinimumWidth(140)
        self.btn_toggle_markers.toggled.connect(self.owner._on_markers_toggled)
        top.addWidget(self.btn_toggle_markers)

        self.btn_close = QPushButton("Обычный размер")
        self.btn_close.clicked.connect(self.close)
        top.addWidget(self.btn_close)
        top.addStretch(1)
        root.addLayout(top)

        mid = QHBoxLayout()
        mid.setSpacing(10)

        left = QVBoxLayout()
        left.setSpacing(6)
        self.slice_label = ClickableSliceLabel()
        self.slice_label.setMinimumSize(640, 640)
        self.slice_label.setSizePolicy(self.slice_label.sizePolicy().Policy.Expanding, self.slice_label.sizePolicy().Policy.Expanding)
        self.slice_label.marker_clicked.connect(self.owner._jump_to_candidate)
        self.slice_label.wheel_delta.connect(self.owner._step_slice)
        left.addWidget(self.slice_label, 1)

        nav = QHBoxLayout()
        self.lbl_slice = QLabel("Срез: —")
        nav.addWidget(self.lbl_slice)
        nav.addStretch(1)
        self.lbl_ticks = QLabel("")
        self.lbl_ticks.setObjectName("muted")
        nav.addWidget(self.lbl_ticks)
        left.addLayout(nav)

        self.slice_slider = CandidateSlider()
        self.slice_slider.valueChanged.connect(self._on_slice_changed)
        left.addWidget(self.slice_slider)
        mid.addLayout(left, 4)

        right = QVBoxLayout()
        right.setSpacing(6)
        right.addWidget(QLabel("Кандидаты"))
        self.candidate_list = QTableWidget(0, 3)
        self.candidate_list.setHorizontalHeaderLabels(["ID", "Статус", "Срез"])
        self.candidate_list.horizontalHeader().setStretchLastSection(True)
        self.candidate_list.setSelectionBehavior(QTableWidget.SelectRows)
        self.candidate_list.setEditTriggers(QTableWidget.NoEditTriggers)
        self.candidate_list.cellClicked.connect(self._on_candidate_clicked)
        right.addWidget(self.candidate_list, 1)
        hint = QLabel("Колёсико мыши — листать срезы. Esc — обычный размер.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        right.addWidget(hint)
        mid.addLayout(right, 1)

        root.addLayout(mid, 1)
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self.close)

    def sync_from_owner(self) -> None:
        self.combo_plane.blockSignals(True)
        idx = self.combo_plane.findData(self.owner._plane)
        if idx >= 0:
            self.combo_plane.setCurrentIndex(idx)
        self.combo_plane.blockSignals(False)

        for spin, owner_spin in ((self.spin_width, self.owner.spin_width), (self.spin_level, self.owner.spin_level)):
            spin.blockSignals(True)
            spin.setValue(owner_spin.value())
            spin.blockSignals(False)

        self.btn_toggle_markers.blockSignals(True)
        self.btn_toggle_markers.setChecked(self.owner._show_markers)
        self.btn_toggle_markers.setText("Скрыть метки" if self.owner._show_markers else "Показать метки")
        self.btn_toggle_markers.blockSignals(False)

        self._sync_slider_range()
        self.slice_slider.blockSignals(True)
        self.slice_slider.setValue(self.owner._slice_index)
        self.slice_slider.blockSignals(False)
        self._refresh_candidates()
        self.render_view()

    def _sync_slider_range(self) -> None:
        if self.owner._volume_zyx is None:
            self.slice_slider.setRange(0, 0)
            return
        axis = PLANE_AXIS[self.owner._plane]
        maximum = max(0, self.owner._volume_zyx.shape[axis] - 1)
        self.slice_slider.blockSignals(True)
        self.slice_slider.setRange(0, maximum)
        self.slice_slider.blockSignals(False)

    def _refresh_candidates(self) -> None:
        candidates = self.owner._candidate_records()
        self.candidate_list.setRowCount(len(candidates))
        shape = self.owner._volume_zyx.shape if self.owner._volume_zyx is not None else None
        for row, cand in enumerate(candidates):
            cid = str(cand.get("candidate_id", ""))
            status = STATUS_LABELS.get(str(cand.get("review_status", "pending")), "")
            slice_text = "—"
            if shape is not None and self.owner._case is not None:
                try:
                    world = np.array([float(cand["coordZ"]), float(cand["coordY"]), float(cand["coordX"])])
                    voxel = world_to_original_voxel(world, self.owner._case.meta)[0]
                    idx = int(np.clip(round(voxel[PLANE_AXIS[self.owner._plane]]), 0, shape[PLANE_AXIS[self.owner._plane]] - 1))
                    slice_text = str(idx)
                except Exception:
                    slice_text = "—"
            self.candidate_list.setItem(row, 0, QTableWidgetItem(cid))
            self.candidate_list.setItem(row, 1, QTableWidgetItem(status))
            self.candidate_list.setItem(row, 2, QTableWidgetItem(slice_text))
        if self.owner._current_candidate_id:
            matches = self.candidate_list.findItems(self.owner._current_candidate_id, Qt.MatchExactly)
            if matches:
                self.candidate_list.selectRow(matches[0].row())

    def _on_candidate_clicked(self, row: int, _col: int) -> None:
        item = self.candidate_list.item(row, 0)
        if item:
            self.owner._jump_to_candidate(item.text())

    def _on_plane_changed(self) -> None:
        plane = str(self.combo_plane.currentData())
        idx = self.owner.combo_plane.findData(plane)
        if idx >= 0 and plane != self.owner._plane:
            self.owner.combo_plane.setCurrentIndex(idx)

    def _on_slice_changed(self, value: int) -> None:
        if value != self.owner._slice_index:
            self.owner.slice_slider.setValue(int(value))

    def _on_window_changed(self) -> None:
        self.owner.spin_width.blockSignals(True)
        self.owner.spin_width.setValue(self.spin_width.value())
        self.owner.spin_width.blockSignals(False)
        self.owner.spin_level.blockSignals(True)
        self.owner.spin_level.setValue(self.spin_level.value())
        self.owner.spin_level.blockSignals(False)
        self.owner._render_view()

    def render_view(self) -> None:
        if self.owner._volume_zyx is None or self.owner._case is None:
            self.slice_label.setText("Срез недоступен")
            self.lbl_slice.setText("Срез: —")
            self.lbl_ticks.setText("")
            return
        # keep controls synced when changed from main window
        for spin, owner_spin in ((self.spin_width, self.owner.spin_width), (self.spin_level, self.owner.spin_level)):
            if spin.value() != owner_spin.value():
                spin.blockSignals(True)
                spin.setValue(owner_spin.value())
                spin.blockSignals(False)
        idx = self.combo_plane.findData(self.owner._plane)
        if idx >= 0 and self.combo_plane.currentIndex() != idx:
            self.combo_plane.blockSignals(True)
            self.combo_plane.setCurrentIndex(idx)
            self.combo_plane.blockSignals(False)
        if self.btn_toggle_markers.isChecked() != self.owner._show_markers:
            self.btn_toggle_markers.blockSignals(True)
            self.btn_toggle_markers.setChecked(self.owner._show_markers)
            self.btn_toggle_markers.setText("Скрыть метки" if self.owner._show_markers else "Показать метки")
            self.btn_toggle_markers.blockSignals(False)
        meta = self.owner._case.meta
        candidates = self.owner._candidate_records()
        shape = self.owner._volume_zyx.shape
        ticks = candidate_slices(candidates, meta, self.owner._plane, shape)
        self.slice_slider.set_candidate_slices(ticks)
        max_idx = shape[PLANE_AXIS[self.owner._plane]] - 1
        self.lbl_slice.setText(f"Срез: {self.owner._slice_index} из {max_idx}")
        self.lbl_ticks.setText(f"Метки кандидатов на шкале: {len(ticks)}" if self.owner._show_markers else "Метки кандидатов скрыты")
        size = self.slice_label.contentsRect().size()
        # Stable render box: avoid zoom/crop jumps when controls relayout (e.g. toggle button text).
        target_w = max(640, size.width() - 4)
        target_h = max(640, size.height() - 4)
        pixmap, markers = render_slice_pixmap(
            self.owner._volume_zyx,
            meta,
            candidates,
            self.owner._plane,
            self.owner._slice_index,
            level=self.owner.spin_level.value(),
            width=self.owner.spin_width.value(),
            target_width=target_w,
            target_height=target_h,
            show_markers=self.owner._show_markers,
        )
        self.slice_label.markers = markers
        self.slice_label.setPixmap(pixmap)
        self._sync_slider_range()
        self.slice_slider.blockSignals(True)
        self.slice_slider.setValue(self.owner._slice_index)
        self.slice_slider.blockSignals(False)
        self._refresh_candidates()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.render_view()

    def closeEvent(self, event) -> None:  # noqa: N802
        self.owner._fullscreen_dialog = None
        super().closeEvent(event)

class DesktopWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Модуль экспертной системы")
        self.setMinimumSize(1024, 700)
        self.resize(1360, 820)

        self._settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
        self._theme_name = str(self._settings.value("theme", "light") or "light").lower()
        if self._theme_name not in {"light", "dark"}:
            self._theme_name = "light"

        self._worker: AnalysisWorker | None = None
        self._case: Any = None
        self._detections = pd.DataFrame()
        self._run_info: dict[str, Any] | None = None
        self._artifacts_meta: dict[str, Any] = {}
        self._image: sitk.Image | None = None
        self._volume_zyx: np.ndarray | None = None
        self._plane = "axial"
        self._slice_index = 0
        self._current_candidate_id: str | None = None
        self._expert_result: dict[str, Any] | None = None
        self._expert_signature: str = ""
        self._updating_table = False
        self._updating_card = False
        self._updating_leading = False
        self._adding_nodule = False
        self._selected_mhd: Path | None = None
        self._show_markers = True
        self._fullscreen_dialog: FullscreenViewerDialog | None = None

        self._build_ui()
        self._apply_theme(self._theme_name, persist=False)
        self._set_running(False)
        self._fit_to_available_screen()

    def _fit_to_available_screen(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        # Leave room for taskbar; shrink only if needed.
        if self.height() > avail.height() or self.width() > avail.width():
            self.resize(min(self.width(), avail.width() - 16), min(self.height(), avail.height() - 16))
        # Keep top-left visible.
        x = min(max(self.x(), avail.left()), max(avail.left(), avail.right() - self.width() + 1))
        y = min(max(self.y(), avail.top()), max(avail.top(), avail.bottom() - self.height() + 1))
        self.move(x, y)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._fit_to_available_screen()

    # ---------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 6)
        root.setSpacing(6)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        self.banner_frame = QFrame()
        self.banner_frame.setObjectName("bannerFrame")
        banner_layout = QHBoxLayout(self.banner_frame)
        banner_layout.setContentsMargins(10, 6, 8, 6)
        banner_layout.setSpacing(8)
        self.banner_label = QLabel(
            "Исследовательский прототип. Результат не является медицинским диагнозом "
            "и требует проверки врачом. Оценка модели — не вероятность рака."
        )
        self.banner_label.setWordWrap(True)
        self.banner_label.setObjectName("bannerLabel")
        banner_layout.addWidget(self.banner_label, 1)
        self.btn_close_banner = QToolButton()
        self.btn_close_banner.setText("✕")
        self.btn_close_banner.setToolTip("Скрыть сообщение на время текущего сеанса")
        self.btn_close_banner.clicked.connect(self.banner_frame.hide)
        banner_layout.addWidget(self.btn_close_banner, 0, Qt.AlignTop)
        top_row.addWidget(self.banner_frame, 1)

        self.btn_settings = QToolButton()
        self.btn_settings.setText("⚙")
        self.btn_settings.setToolTip("Настройки")
        self.btn_settings.clicked.connect(self._open_settings)
        top_row.addWidget(self.btn_settings, 0, Qt.AlignTop)
        root.addLayout(top_row)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        left = self._build_left_panel()
        right = self._build_right_panel()
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([640, 700])
        root.addWidget(splitter, 1)

        self.statusBar().showMessage("")

    def _build_left_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 4, 0)
        layout.setSpacing(6)

        # --- Выбор файла и запуск ---
        file_box = QGroupBox("Выбор и запуск анализа КТ")
        fl = QVBoxLayout(file_box)
        fl.setSpacing(5)
        row1 = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("Путь к файлу КТ (.mhd / .raw / .zraw)")
        self.path_edit.returnPressed.connect(self._validate_selected_path)
        self.btn_browse = QPushButton("Выбрать файл КТ")
        self.btn_browse.clicked.connect(self._browse_ct_file)
        row1.addWidget(self.path_edit, 1)
        row1.addWidget(self.btn_browse)
        fl.addLayout(row1)

        row2 = QHBoxLayout()
        self.btn_run = QPushButton("Запустить анализ")
        self.btn_run.setObjectName("primary")
        self.btn_run.clicked.connect(lambda: self._start_analysis(repeat=False))
        self.btn_repeat = QPushButton("Загрузить другой файл")
        self.btn_repeat.clicked.connect(lambda: self._start_analysis(repeat=True))
        row2.addWidget(self.btn_run, 1)
        row2.addWidget(self.btn_repeat, 1)
        fl.addLayout(row2)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("%p%")
        fl.addWidget(self.progress)
        self.lbl_status = QLabel("Файл КТ не выбран.")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("color: #445; font-size: 11px;")
        fl.addWidget(self.lbl_status)
        layout.addWidget(file_box)

        # --- Просмотр срезов ---
        view_box = QGroupBox("Просмотр срезов")
        vl = QVBoxLayout(view_box)
        vl.setSpacing(5)
        plane_row = QHBoxLayout()
        plane_row.addWidget(QLabel("Плоскость:"))
        self.combo_plane = QComboBox()
        for key, label in PLANE_LABELS.items():
            self.combo_plane.addItem(label, key)
        self.combo_plane.currentIndexChanged.connect(self._on_plane_changed)
        plane_row.addWidget(self.combo_plane)
        plane_row.addStretch(1)
        self.lbl_slice = QLabel("Срез: —")
        plane_row.addWidget(self.lbl_slice)
        vl.addLayout(plane_row)

        self.slice_slider = CandidateSlider()
        self.slice_slider.setRange(0, 0)
        self.slice_slider.valueChanged.connect(self._on_slice_changed)
        vl.addWidget(self.slice_slider)
        self.lbl_ticks = QLabel("Метки на шкале — срезы с кандидатами.")
        self.lbl_ticks.setObjectName("muted")
        self.lbl_ticks.setStyleSheet("font-size: 10px;")
        vl.addWidget(self.lbl_ticks)

        win_row = QHBoxLayout()
        win_row.addWidget(QLabel("Окно (HU):"))
        self.spin_width = QSpinBox()
        self.spin_width.setRange(200, 4000)
        self.spin_width.setSingleStep(100)
        self.spin_width.setValue(int(DEFAULT_LUNG_WINDOW_WIDTH))
        self.spin_width.valueChanged.connect(self._render_view)
        win_row.addWidget(self.spin_width)
        win_row.addWidget(QLabel("Уровень (HU):"))
        self.spin_level = QSpinBox()
        self.spin_level.setRange(-1500, 500)
        self.spin_level.setSingleStep(50)
        self.spin_level.setValue(int(DEFAULT_LUNG_WINDOW_LEVEL))
        self.spin_level.valueChanged.connect(self._render_view)
        win_row.addWidget(self.spin_level)
        self.btn_reset_window = QPushButton("Сбросить окно")
        self.btn_reset_window.setObjectName("secondary")
        self.btn_reset_window.clicked.connect(self._reset_window)
        win_row.addWidget(self.btn_reset_window)
        vl.addLayout(win_row)

        action_row = QHBoxLayout()
        self.btn_toggle_markers = QPushButton("Скрыть метки")
        self.btn_toggle_markers.setObjectName("secondary")
        self.btn_toggle_markers.setCheckable(True)
        self.btn_toggle_markers.setChecked(True)
        self.btn_toggle_markers.setMinimumWidth(140)
        self.btn_toggle_markers.toggled.connect(self._on_markers_toggled)
        action_row.addWidget(self.btn_toggle_markers)
        self.btn_add_nodule = QPushButton("Добавить узелок на срезе")
        self.btn_add_nodule.setObjectName("secondary")
        self.btn_add_nodule.setCheckable(True)
        self.btn_add_nodule.setEnabled(False)
        self.btn_add_nodule.toggled.connect(self._on_add_nodule_toggled)
        action_row.addWidget(self.btn_add_nodule)
        self.btn_fullscreen = QPushButton(" Во весь экран ")
        self.btn_fullscreen.clicked.connect(self._open_fullscreen_viewer)
        action_row.addWidget(self.btn_fullscreen)
        action_row.addStretch(1)
        vl.addLayout(action_row)

        self.slice_label = ClickableSliceLabel()
        self.slice_label.setText("Запустите анализ, чтобы посмотреть срезы КТ")
        self.slice_label.marker_clicked.connect(self._jump_to_candidate)
        self.slice_label.slice_clicked.connect(self._on_slice_clicked)
        self.slice_label.wheel_delta.connect(self._step_slice)
        vl.addWidget(self.slice_label, 1)
        self.lbl_legend = QLabel(
            "Цвет метки: жёлтый — не проверен, зелёный — подтверждён, красный — отклонён. "
            "Нажмите на метку или кнопку «К срезу» для перехода к карточке. "
            "«Добавить узелок на срезе» — укажите точку на КТ для находки, пропущенной детектором."
        )
        self.lbl_legend.setWordWrap(True)
        self.lbl_legend.setObjectName("muted")
        self.lbl_legend.setStyleSheet("font-size: 10px; padding-top: 2px;")
        vl.addWidget(self.lbl_legend)
        layout.addWidget(view_box, 1)
        return panel

    def _build_right_panel(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.setSpacing(6)
        scroll.setWidget(content)

        # --- Результат нейросети ---
        nn_box = QGroupBox("Результат нейросети")
        nlay = QVBoxLayout(nn_box)
        nlay.setSpacing(4)
        self.lbl_summary = QLabel("Анализ ещё не запускался.")
        self.lbl_summary.setWordWrap(True)
        nlay.addWidget(self.lbl_summary)
        self.lbl_nn_meta = QLabel("")
        self.lbl_nn_meta.setWordWrap(True)
        self.lbl_nn_meta.setStyleSheet("color: #555; font-size: 10px;")
        nlay.addWidget(self.lbl_nn_meta)
        lay.addWidget(nn_box)

        # --- Единые карточки узелков (таблица) ---
        cand_box = QGroupBox("Карточки узелков (кандидаты и находки врача)")
        cl = QVBoxLayout(cand_box)
        cl.setSpacing(4)
        self.table = QTableWidget(0, 10)
        self.table.setHorizontalHeaderLabels([
            "ID", "Источник", "Статус", "Оценка модели", "Размер модели, мм",
            "Размер (врач), мм", "Тип / признак", "X / Y / Z, мм", "Комментарий", "Переход",
        ])
        self.table.horizontalHeader().setStretchLastSection(False)
        for col, width in enumerate([42, 112, 105, 85, 90, 95, 130, 145, 140, 62]):
            self.table.setColumnWidth(col, width)
        self.table.setMinimumHeight(170)
        self.table.setMaximumHeight(230)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.DoubleClicked | QTableWidget.SelectedClicked)
        self.table.cellChanged.connect(self._on_cell_changed)
        self.table.cellClicked.connect(self._on_cell_clicked)
        cl.addWidget(self.table)
        lay.addWidget(cand_box)

        # --- Карточка выбранного узелка ---
        card_box = QGroupBox("Карточка узелка")
        klay = QVBoxLayout(card_box)
        klay.setSpacing(4)
        self.lbl_card_title = QLabel("Карточка не выбрана: выберите строку таблицы или метку на срезе.")
        self.lbl_card_title.setWordWrap(True)
        self.lbl_card_title.setStyleSheet("font-weight: 600;")
        klay.addWidget(self.lbl_card_title)
        self.lbl_card_raw = QLabel("Исходные данные DPN-26: —")
        self.lbl_card_raw.setWordWrap(True)
        self.lbl_card_raw.setObjectName("muted")
        klay.addWidget(self.lbl_card_raw)

        card_grid = QGridLayout()
        card_grid.setSpacing(5)
        self.card_status = ExpertComboBox([(lab, key) for lab, key in zip(STATUS_OPTIONS, STATUS_KEYS)])
        self.card_diameter = SizeSpinBox()
        self.card_type = ExpertComboBox(NODULE_TYPE_OPTIONS)
        self.card_subsolid = ExpertComboBox(SUBSOLID_OPTIONS)
        self.card_comment = QLineEdit()
        self.card_comment.setPlaceholderText("Комментарий врача (не указан)")
        self.chk_card_leading = QCheckBox("Ведущий (наиболее подозрительный)")
        self.chk_card_leading.setToolTip(
            "Указать врачом при нескольких узелках разных категорий размера. "
            "Система не выбирает определяющий узелок по максимальному диаметру или оценке DPN-26."
        )
        card_grid.addWidget(QLabel("Статус:"), 0, 0)
        card_grid.addWidget(self.card_status, 0, 1)
        card_grid.addWidget(QLabel("Размер (врач), мм:"), 0, 2)
        card_grid.addWidget(self.card_diameter, 0, 3)
        card_grid.addWidget(QLabel("Тип узелка:"), 1, 0)
        card_grid.addWidget(self.card_type, 1, 1)
        card_grid.addWidget(QLabel("Признак (субсолидный):"), 1, 2)
        card_grid.addWidget(self.card_subsolid, 1, 3)
        card_grid.addWidget(QLabel("Комментарий:"), 2, 0)
        card_grid.addWidget(self.card_comment, 2, 1, 1, 2)
        card_grid.addWidget(self.chk_card_leading, 2, 3)
        klay.addLayout(card_grid)

        self.card_status.currentIndexChanged.connect(self._on_card_field_changed)
        self.card_diameter.valueChanged.connect(self._on_card_field_changed)
        self.card_type.currentIndexChanged.connect(self._on_card_field_changed)
        self.card_subsolid.currentIndexChanged.connect(self._on_card_field_changed)
        self.card_comment.textChanged.connect(self._on_card_comment_changed)
        self.chk_card_leading.toggled.connect(self._on_card_leading_toggled)
        self._set_card_editing_enabled(False)
        lay.addWidget(card_box)

        # --- Дополнительные настройки (свёрнуты по умолчанию) ---
        adv = CollapsibleBox("Дополнительные настройки")
        form = QFormLayout()
        form.setSpacing(3)
        self.adv_controls: dict[str, QWidget] = {}

        self.combo_device = QComboBox()
        self.combo_device.addItem("Авто", "auto")
        self.combo_device.addItem("Центральный процессор", "cpu")
        self.combo_device.addItem("Видеокарта (CUDA)", "cuda")
        form.addRow("Устройство вычислений:", self.combo_device)
        self.adv_controls["device"] = self.combo_device

        def add_int(key: str, label: str, default: int, lo: int, hi: int, step: int = 1) -> None:
            sp = QSpinBox()
            sp.setRange(lo, hi)
            sp.setSingleStep(step)
            sp.setValue(int(default))
            form.addRow(label, sp)
            self.adv_controls[key] = sp

        def add_double(key: str, label: str, default: float, lo: float, hi: float, step: float, dec: int = 2) -> None:
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setSingleStep(step)
            sp.setDecimals(dec)
            sp.setValue(float(default))
            form.addRow(label, sp)
            self.adv_controls[key] = sp

        add_int("side_len", "Размер блока инференса (пиксели):", DEFAULT_INFERENCE["side_len"], 32, 512, 16)
        add_int("margin", "Перекрытие блоков (пиксели):", DEFAULT_INFERENCE["margin"], 0, 128, 8)
        add_double("det_thresh", "Порог детекции (сырой скор):", DEFAULT_INFERENCE["det_thresh"], -20.0, 20.0, 0.1, 2)
        add_double("nms_threshold", "Порог подавления не-maximum (NMS):", DEFAULT_INFERENCE["nms_threshold"], 0.0, 1.0, 0.01, 2)
        add_double("min_diameter", "Минимальный диаметр кандидата (мм):", DEFAULT_INFERENCE["min_diameter"], 0.0, 50.0, 0.5, 1)
        add_int("max_candidates", "Максимальное число кандидатов:", DEFAULT_INFERENCE["max_candidates"], 1, 200, 1)
        add_int("batch_size", "Размер пакета:", DEFAULT_INFERENCE["batch_size"], 1, 16, 1)
        chk_amp = QCheckBox("Использовать ускорение на CUDA (AMP)")
        chk_amp.setChecked(bool(DEFAULT_INFERENCE["amp"]))
        form.addRow("", chk_amp)
        self.adv_controls["amp"] = chk_amp
        adv.content_layout().addLayout(form)
        lay.addWidget(adv)

        # --- Модуль экспертной системы (название ровно как требуется) ---
        expert_box = QGroupBox("Модуль экспертной системы")
        el = QVBoxLayout(expert_box)
        el.setSpacing(5)
        self.lbl_expert_basis = QLabel(
            "Число узелков, размер и морфология берутся из подтверждённых карточек; "
            "возраст, риск и условия применимости задаются один раз на исследование."
        )
        self.lbl_expert_basis.setWordWrap(True)
        self.lbl_expert_basis.setStyleSheet("color: #555; font-size: 10px;")
        el.addWidget(self.lbl_expert_basis)

        grid = QGridLayout()
        grid.setSpacing(5)
        self.expert_risk = ExpertComboBox(RISK_OPTIONS)
        self.expert_age = ExpertSpinBox()
        self.expert_leading = ExpertComboBox([("Не указан", None)])
        self.chk_review_complete = QCheckBox("Просмотр находок завершён")

        grid.addWidget(QLabel("Клинический риск (солидный):"), 0, 0)
        grid.addWidget(self.expert_risk, 0, 1)
        grid.addWidget(QLabel("Возраст, лет:"), 0, 2)
        grid.addWidget(self.expert_age, 0, 3)
        grid.addWidget(QLabel("Ведущий узелок:"), 1, 0)
        grid.addWidget(self.expert_leading, 1, 1)
        grid.addWidget(self.chk_review_complete, 1, 2, 1, 2)
        el.addLayout(grid)

        excl = QHBoxLayout()
        self.chk_screening = QCheckBox("Скрининг рака лёгкого")
        self.chk_primary = QCheckBox("Известная первичная опухоль")
        self.chk_immuno = QCheckBox("Иммуносупрессия")
        excl.addWidget(self.chk_screening)
        excl.addWidget(self.chk_primary)
        excl.addWidget(self.chk_immuno)
        el.addLayout(excl)

        self.btn_expert = QPushButton("Обновить экспертный вывод")
        self.btn_expert.clicked.connect(self._evaluate_expert)
        el.addWidget(self.btn_expert)
        for widget in (
            self.expert_risk,
            self.expert_age,
            self.chk_review_complete,
            self.chk_screening,
            self.chk_primary,
            self.chk_immuno,
        ):
            if isinstance(widget, ExpertSpinBox):
                signal = widget.valueChanged
            elif isinstance(widget, QCheckBox):
                signal = widget.toggled
            else:
                signal = widget.currentIndexChanged
            signal.connect(self._on_study_input_changed)
        self.expert_leading.currentIndexChanged.connect(self._on_leading_combo_changed)
        lay.addWidget(expert_box)

        # --- Результат экспертного модуля ---
        res_box = QGroupBox("Результат экспертного модуля")
        rl = QVBoxLayout(res_box)
        self.txt_expert = QPlainTextEdit()
        self.txt_expert.setReadOnly(True)
        self.txt_expert.setMaximumHeight(190)
        self.txt_expert.setPlainText("Экспертный вывод не рассчитывался.")
        rl.addWidget(self.txt_expert)
        lay.addWidget(res_box)

        # --- Отчёт ---
        rep_box = QGroupBox("Отчёт")
        rpl = QHBoxLayout(rep_box)
        self.btn_report = QPushButton("Сформировать PDF-отчёт")
        self.btn_report.clicked.connect(self._create_report)
        rpl.addWidget(self.btn_report)
        self.btn_report.setEnabled(False)
        lay.addWidget(rep_box)
        lay.addStretch(1)
        return scroll

    # ---------------------------------------------------------------- Настройки/тема
    def _open_settings(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Настройки")
        layout = QVBoxLayout(dlg)
        layout.addWidget(QLabel("Тема интерфейса:"))
        combo = QComboBox()
        combo.addItem("Светлая", "light")
        combo.addItem("Тёмная", "dark")
        idx = combo.findData(self._theme_name)
        if idx >= 0:
            combo.setCurrentIndex(idx)
        layout.addWidget(combo)
        hint = QLabel("Тема сохраняется и будет применена при следующем запуске.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        layout.addWidget(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(dlg.reject)
        buttons.accepted.connect(dlg.accept)
        layout.addWidget(buttons)
        combo.currentIndexChanged.connect(lambda: self._apply_theme(str(combo.currentData())))
        dlg.exec()

    def _apply_theme(self, name: str, *, persist: bool = True) -> None:
        theme = LIGHT_THEME if name == "light" else DARK_THEME
        self._theme_name = theme["name"]
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(build_stylesheet(theme))
        # Banner uses warning-like palette but must remain readable in both themes.
        self.banner_frame.setStyleSheet(
            f"QFrame#bannerFrame {{ background-color: {theme['warn_bg']}; border: 1px solid {theme['warn_border']}; border-radius: 6px; }}"
            f"QLabel#bannerLabel {{ color: {theme['warn_text']}; background: transparent; font-weight: 600; }}"
        )
        self.btn_close_banner.setStyleSheet(
            f"QToolButton {{ color: {theme['warn_text']}; border: none; background: transparent; padding: 2px 6px; font-size: 13px; }}"
            f"QToolButton:hover {{ background-color: rgba(0, 0, 0, 20); border-radius: 4px; }}"
        )
        self._apply_status_style()
        if persist:
            self._settings.setValue("theme", self._theme_name)
        if self._fullscreen_dialog is not None:
            self._fullscreen_dialog.setStyleSheet(app.styleSheet() if app else "")

    def _status_color(self, *, error: bool) -> str:
        theme = LIGHT_THEME if self._theme_name == "light" else DARK_THEME
        return theme["danger"] if error else theme["success"]

    def _apply_status_style(self) -> None:
        # Re-apply current status color using theme.
        text = self.lbl_status.text() or ""
        is_error = "не найден" in text.lower() or "ошибка" in text.lower() or "не удалось" in text.lower() or "повреж" in text.lower()
        color = self._status_color(error=is_error)
        self.lbl_status.setStyleSheet(f"color: {color}; font-size: 11px;")

    def _sync_marker_ui(self) -> None:
        self._on_markers_toggled(self._show_markers)

    def _on_markers_toggled(self, checked: bool) -> None:
        self._show_markers = bool(checked)
        text = "Скрыть метки" if self._show_markers else "Показать метки"
        if hasattr(self, "btn_toggle_markers"):
            self.btn_toggle_markers.blockSignals(True)
            self.btn_toggle_markers.setChecked(self._show_markers)
            self.btn_toggle_markers.setText(text)
            self.btn_toggle_markers.blockSignals(False)
        if self._fullscreen_dialog is not None:
            self._fullscreen_dialog.btn_toggle_markers.blockSignals(True)
            self._fullscreen_dialog.btn_toggle_markers.setChecked(self._show_markers)
            self._fullscreen_dialog.btn_toggle_markers.setText(text)
            self._fullscreen_dialog.btn_toggle_markers.blockSignals(False)
        self._render_view()

    def _open_fullscreen_viewer(self) -> None:
        if self._volume_zyx is None or self._case is None:
            QMessageBox.information(self, "Просмотр КТ", "Сначала загрузите исследование и выполните анализ/просмотр среза.")
            return
        if self._fullscreen_dialog is None:
            self._fullscreen_dialog = FullscreenViewerDialog(self)
        self._fullscreen_dialog.sync_from_owner()
        self._fullscreen_dialog.show()
        # Maximize within available screen area (keeps taskbar visible on Windows).
        self._fullscreen_dialog.showMaximized()
        self._fullscreen_dialog.raise_()
        self._fullscreen_dialog.activateWindow()

    def _step_slice(self, delta: int) -> None:
        if self.slice_slider.maximum() <= self.slice_slider.minimum():
            return
        self.slice_slider.setValue(self.slice_slider.value() + (1 if delta > 0 else -1))

    # ---------------------------------------------------------------- Файл КТ
    def _browse_ct_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Выбрать файл КТ",
            "",
            "Файлы КТ (*.mhd *.raw *.zraw);;MetaImage (*.mhd);;Данные RAW/ZRAW (*.raw *.zraw);;Все файлы (*)",
        )
        if path:
            self.path_edit.setText(path)
        self._validate_selected_path()

    def _browse_mhd(self) -> None:
        # Backward-compatible alias.
        self._browse_ct_file()

    def _validate_selected_path(self) -> Path | None:
        raw = self.path_edit.text().strip().strip('"')
        if not raw:
            self._selected_mhd = None
            self._set_status("Файл КТ не выбран.", error=False)
            return None
        try:
            header = self._resolve_selection(raw)
        except (MhdResolutionError, ValueError, FileNotFoundError, OSError) as exc:
            self._selected_mhd = None
            self._set_status(str(exc), error=True)
            self.statusBar().showMessage("Проверьте выбранный файл КТ.")
            return None
        selected = Path(raw)
        info = ""
        if header.dim_size_xyz is not None:
            info = f" | размер {header.dim_size_xyz[0]}×{header.dim_size_xyz[1]}×{header.dim_size_xyz[2]}"
        if selected.suffix.lower() in {".raw", ".zraw"}:
            prefix = f"Выбран файл данных {selected.name}. Найден заголовок: {header.mhd_path.name}."
        else:
            prefix = f"Файл выбран: {header.mhd_path.name}."
        self._set_status(
            f"{prefix} Данные: {header.data_file_name}"
            f"{' (сжатый)' if header.compressed else ''}{info}.",
            error=False,
        )
        self.btn_run.setEnabled(True)
        return header.mhd_path

    def _resolve_selection(self, raw: str) -> Any:
        selected = Path(raw)
        suffix = selected.suffix.lower()
        if suffix == ".mhd":
            header = resolve_ct_selection(selected)
            self._selected_mhd = header.mhd_path
            return header
        if suffix in {".raw", ".zraw"}:
            if self._selected_mhd and self._selected_mhd.exists():
                try:
                    header = resolve_ct_selection(selected, selected_mhd=self._selected_mhd)
                    return header
                except MhdResolutionError:
                    pass
            candidates = find_mhd_candidates_for_data(selected)
            if not candidates:
                raise MissingMhdForDataError(selected)
            if len(candidates) == 1:
                header = resolve_ct_selection(selected, selected_mhd=candidates[0])
                self._selected_mhd = header.mhd_path
                return header
            choice, ok = QInputDialog.getItem(
                self,
                "Выберите заголовок .mhd",
                f"Для {selected.name} найдено несколько заголовков .mhd. Выберите подходящий:",
                [str(p) for p in candidates],
                0,
                False,
            )
            if not ok or not choice:
                raise AmbiguousMhdForDataError(selected, candidates)
            chosen = Path(choice)
            header = resolve_ct_selection(selected, selected_mhd=chosen)
            self._selected_mhd = header.mhd_path
            return header
        raise ValueError("Поддерживаются только файлы .mhd, .raw и .zraw.")

    def _set_status(self, text: str, *, error: bool = False) -> None:
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet(f"color: {self._status_color(error=error)}; font-size: 11px;")

    # ---------------------------------------------------------------- Анализ
    def _inference_params(self) -> dict[str, Any]:
        return {
            "side_len": int(self.adv_controls["side_len"].value()),
            "margin": int(self.adv_controls["margin"].value()),
            "det_thresh": float(self.adv_controls["det_thresh"].value()),
            "nms_threshold": float(self.adv_controls["nms_threshold"].value()),
            "min_diameter": float(self.adv_controls["min_diameter"].value()),
            "max_candidates": int(self.adv_controls["max_candidates"].value()),
            "batch_size": int(self.adv_controls["batch_size"].value()),
            "amp": bool(self.adv_controls["amp"].isChecked()),
        }

    def _device(self) -> str:
        return str(self.combo_device.currentData())

    def _start_analysis(self, *, repeat: bool) -> None:
        if self._worker is not None and self._worker.isRunning():
            return  # защита от параллельного запуска
        source = self._validate_selected_path()
        if source is None:
            QMessageBox.warning(self, "Проверка файла КТ", self.lbl_status.text())
            return
        if repeat and self._case is not None:
            answer = self._ask_save_before_repeat()
            if answer == "cancel":
                return
            if answer == "save":
                self._save_current_results()
        self._set_running(True)
        self.progress.setValue(0)
        self._worker = AnalysisWorker(source, self._inference_params(), self._device(), selected_mhd=self._selected_mhd, parent=self)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_analysis_finished)
        self._worker.failed.connect(self._on_analysis_failed)
        self._worker.start()

    def _ask_save_before_repeat(self) -> str:
        box = QMessageBox(self)
        box.setWindowTitle("Повторный анализ")
        box.setText("Сохранить текущие результаты и исправления перед повторным анализом?")
        box.setInformativeText("Подтверждения, отклонения, размеры и комментарии будут потеряны при повторе.")
        save_btn = box.addButton("Сохранить и продолжить", QMessageBox.AcceptRole)
        discard_btn = box.addButton("Повторить без сохранения", QMessageBox.DestructiveRole)
        box.addButton("Отмена", QMessageBox.RejectRole)
        box.setDefaultButton(save_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is save_btn:
            return "save"
        if clicked is discard_btn:
            return "discard"
        return "cancel"

    def _save_current_results(self) -> None:
        default_name = f"результаты_{self._case.case_id if self._case else 'kt'}.json"
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить текущие результаты", default_name, "JSON (*.json)")
        if not path:
            return
        payload = {
            "source_path": self._case.source_path if self._case else self.path_edit.text(),
            "saved_at": datetime.now().astimezone().isoformat(),
            "detections": self._detections.to_dict(orient="records") if not self._detections.empty else [],
            "expert_inputs": self._expert_inputs(),
            "expert_result": self._expert_result,
            "result_signature": self._expert_signature,
        }
        try:
            Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            self.statusBar().showMessage(f"Результаты сохранены: {path}", 6000)
        except OSError as exc:
            QMessageBox.warning(self, "Сохранение результатов", f"Не удалось сохранить файл: {exc}")

    def _set_running(self, running: bool) -> None:
        self.btn_browse.setEnabled(not running)
        self.btn_run.setEnabled(not running)
        self.btn_repeat.setEnabled(not running and self._case is not None)
        self.path_edit.setEnabled(not running)
        self.btn_expert.setEnabled(not running)
        self.btn_add_nodule.setEnabled(not running and self._case is not None)
        self.btn_report.setEnabled(not running and self._case is not None)
        self.progress.setVisible(running or self._case is not None)

    def _on_progress(self, message: str, percent: int) -> None:
        self.lbl_status.setText(message)
        self.progress.setValue(percent)
        self.statusBar().showMessage(message)

    def _on_analysis_finished(self, case, detections, run_info, artifacts_meta) -> None:
        self._worker = None
        self._case = case
        self._detections = detections.copy()
        self._run_info = run_info
        self._artifacts_meta = artifacts_meta or {}
        view_path = (case.meta or {}).get("resolved_mhd_path") or case.source_path
        try:
            self._image = sitk.ReadImage(str(view_path))
            self._volume_zyx = sitk.GetArrayFromImage(self._image)
        except Exception as exc:  # noqa: BLE001
            self._on_analysis_failed(f"Не удалось прочитать исходный КТ для просмотра: {exc}")
            return
        self._current_candidate_id = None
        self._expert_result = None
        self._expert_signature = ""
        self.btn_add_nodule.blockSignals(True)
        self.btn_add_nodule.setChecked(False)
        self.btn_add_nodule.blockSignals(False)
        self._adding_nodule = False
        self.slice_label.set_point_picking(False)
        self.chk_review_complete.blockSignals(True)
        self.chk_review_complete.setChecked(False)
        self.chk_review_complete.blockSignals(False)
        self._update_summary()
        self._fill_table()
        self._reset_plane_and_slice()
        self._sync_marker_ui()
        self._set_running(False)
        self._evaluate_expert()
        seg = (case.meta.get("segmentation") or {})
        seg_note = (
            "; использована резервная сегментация лёгких (точность ниже)"
            if seg.get("fallback") else "; официальная маска лёгких LUNA16"
        )
        self._set_status(
            f"Анализ завершён. Обнаружено кандидатов: {len(self._detections)}"
            f"{seg_note}. Время инференса: {(run_info.get('timing') or {}).get('inference_seconds', 0):.1f} с.",
            error=False,
        )
        self.statusBar().showMessage("Анализ завершён. Интерфейс готов к проверке кандидатов.")

    def _on_analysis_failed(self, message: str) -> None:
        self._worker = None
        self._set_running(False)
        self._set_status(f"Ошибка анализа: {message}", error=True)
        self.statusBar().showMessage("Ошибка анализа")
        QMessageBox.critical(self, "Ошибка анализа", message)

    def _update_summary(self) -> None:
        self._ensure_candidate_columns()
        n = len(self._detections)
        if self._detections.empty:
            self.lbl_summary.setText("Кандидатов не обнаружено. Требуется проверка специалистом.")
        else:
            confirmed_n = int((self._detections["review_status"] == "accepted").sum())
            self.lbl_summary.setText(
                f"Обнаружено кандидатов: {n}. Подтверждено карточек: {confirmed_n}. "
                "Размер и морфология для эксперта — из подтверждённых карточек."
            )
        statuses = self._detections["review_status"].value_counts().to_dict() if n else {}
        counts = ", ".join(
            f"{STATUS_LABELS.get(k, k)}: {int(statuses.get(k, 0))}" for k in STATUS_KEYS
        )
        timing = ((self._run_info or {}).get("timing") or {}).get("inference_seconds")
        seg = ((self._case.meta if self._case else {}) or {}).get("segmentation") or {}
        seg_text = "резервная" if seg.get("fallback") else "LUNA16"
        self.lbl_nn_meta.setText(
            f"Статусы кандидатов: {counts}. Оценка модели (score) — это выход детектора "
            f"DeepLung DPN-26 после постобработки, НЕ вероятность рака и НЕ диагноз. "
            f"Сегментация: {seg_text}. Время инференса: {timing:.1f} с." if timing is not None else
            f"Статусы кандидатов: {counts}. Оценка модели — НЕ вероятность рака и НЕ диагноз."
        )

    # ---------------------------------------------------------------- Единая карточка узелка
    @staticmethod
    def _fmt_num(value: Any, digits: int = 2) -> str:
        try:
            num = float(value)
        except (TypeError, ValueError):
            return "Не указано"
        if not np.isfinite(num):
            return "Не указано"
        return f"{num:.{digits}f}"

    def _ensure_candidate_columns(self) -> None:
        if self._detections.empty:
            self._detections = pd.DataFrame(columns=[
                "candidate_id", "source", "review_status", "score", "diameter_mm",
                "physician_diameter_mm", "nodule_type", "subsolid_features",
                "physician_comment", "is_leading",
                "coordX", "coordY", "coordZ", "z_voxel", "y_voxel", "x_voxel",
            ])
        for col, default in [
            ("source", SOURCE_DPN26),
            ("review_status", "pending"),
            ("score", np.nan),
            ("diameter_mm", np.nan),
            ("physician_diameter_mm", np.nan),
            ("nodule_type", None),
            ("subsolid_features", None),
            ("physician_comment", ""),
            ("is_leading", False),
        ]:
            if col not in self._detections.columns:
                self._detections[col] = default
        self._detections["source"] = self._detections["source"].fillna(SOURCE_DPN26)
        self._detections["review_status"] = self._detections["review_status"].fillna("pending")
        self._detections["physician_comment"] = self._detections["physician_comment"].fillna("")
        self._detections["physician_diameter_mm"] = pd.to_numeric(
            self._detections["physician_diameter_mm"], errors="coerce"
        )
        self._detections["diameter_mm"] = pd.to_numeric(self._detections["diameter_mm"], errors="coerce")
        self._detections["score"] = pd.to_numeric(self._detections["score"], errors="coerce")
        self._detections["is_leading"] = self._detections["is_leading"].fillna(False).astype(bool)
        # Ведущий узелок может быть назначен только среди подтверждённых карточек.
        self._detections.loc[
            self._detections["review_status"] != "accepted", "is_leading"
        ] = False
        if int(self._detections["is_leading"].sum()) > 1:
            self._detections["is_leading"] = False

    def _card_text_summary(self, r: Any) -> str:
        from app.core.fleischner import RU_FIELD_VALUE

        ntype = RU_FIELD_VALUE.get(str(r.get("nodule_type") or ""), "Тип: Не указано")
        feat = r.get("subsolid_features")
        if feat:
            return f"{ntype}, {RU_FIELD_VALUE.get(str(feat), str(feat))}"
        return ntype

    def _fill_table(self) -> None:
        self._updating_table = True
        self.table.blockSignals(True)
        self._ensure_candidate_columns()
        self.table.setRowCount(len(self._detections))
        for row_idx, (_, r) in enumerate(self._detections.iterrows()):
            cid = str(r.get("candidate_id", f"c{row_idx + 1}"))
            item_id = QTableWidgetItem(cid)
            item_id.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)
            self.table.setItem(row_idx, 0, item_id)

            combo = ExpertComboBox([(lab, key) for lab, key in zip(STATUS_OPTIONS, STATUS_KEYS)])
            combo.set_current_code(str(r.get("review_status", "pending")))
            self.table.setCellWidget(row_idx, 2, combo)
            combo.currentIndexChanged.connect(
                lambda _i, idx=row_idx: self._update_status_for_row(idx)
            )

            for col, value, editable in [
                (1, str(r.get("source") or SOURCE_DPN26), False),
                (3, self._fmt_num(r.get("score"), 4), False),
                (4, self._fmt_num(r.get("diameter_mm")), False),
                (5, self._fmt_num(r.get("physician_diameter_mm")), True),
                (6, self._card_text_summary(r), False),
                (7, f"{self._fmt_num(r.get('coordX'), 1)} / {self._fmt_num(r.get('coordY'), 1)} / {self._fmt_num(r.get('coordZ'), 1)}", False),
                (8, str(r.get("physician_comment", "") or ""), True),
            ]:
                it = QTableWidgetItem(value)
                it.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled | (Qt.ItemIsEditable if editable else Qt.NoItemFlags))
                self.table.setItem(row_idx, col, it)

            btn = QPushButton("К срезу")
            btn.clicked.connect(lambda _checked=False, cid_=cid: self._jump_to_candidate(cid_))
            self.table.setCellWidget(row_idx, 9, btn)
        self.table.blockSignals(False)
        self._updating_table = False
        self._highlight_row(self._current_candidate_id)
        self._load_card(self._current_candidate_id)
        self._refresh_leading_combo()

    def _update_status_for_row(self, row_idx: int) -> None:
        if self._updating_table or row_idx >= len(self._detections):
            return
        combo = self.table.cellWidget(row_idx, 2)
        if combo is None:
            return
        self._detections.iloc[row_idx, self._detections.columns.get_loc("review_status")] = combo.current_code()
        self._detections["is_leading"] = False
        self._ensure_candidate_columns()
        self._update_summary()
        self._load_card(self._current_candidate_id)
        self._render_view()
        self._evaluate_expert()

    def _on_cell_changed(self, row: int, col: int) -> None:
        if self._updating_table or row >= len(self._detections):
            return
        item = self.table.item(row, col)
        if item is None:
            return
        if col == 5:
            text = item.text().replace(",", ".").strip()
            if not text or text == "Не указано":
                val: float | None = None
            else:
                try:
                    val = float(text)
                    if val < 0:
                        raise ValueError
                except ValueError:
                    self._updating_table = True
                    item.setText(self._fmt_num(self._detections.iloc[row].get("physician_diameter_mm")))
                    self._updating_table = False
                    self._set_status("Некорректный диаметр: введите число в мм или «Не указано».", error=True)
                    return
            self._detections.iloc[row, self._detections.columns.get_loc("physician_diameter_mm")] = val
            self._detections["is_leading"] = False
            self._load_card(self._current_candidate_id)
            self._render_view()
            self._evaluate_expert()
        elif col == 8:
            self._detections.iloc[row, self._detections.columns.get_loc("physician_comment")] = item.text()
            self._load_card(self._current_candidate_id)

    def _on_cell_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._detections):
            cid = str(self._detections.iloc[row].get("candidate_id", ""))
            if cid:
                self._jump_to_candidate(cid)

    def _highlight_row(self, candidate_id: str | None) -> None:
        self.table.blockSignals(True)
        if candidate_id:
            matches = self.table.findItems(candidate_id, Qt.MatchExactly)
            if matches:
                row = matches[0].row()
                self.table.selectRow(row)
                self.table.scrollToItem(matches[0])
        else:
            self.table.clearSelection()
        self.table.blockSignals(False)

    def _set_card_editing_enabled(self, enabled: bool) -> None:
        for widget in (
            self.card_status, self.card_diameter, self.card_type,
            self.card_subsolid, self.card_comment, self.chk_card_leading,
        ):
            widget.setEnabled(bool(enabled))

    def _current_card_row(self) -> int | None:
        if not self._current_candidate_id or self._detections.empty:
            return None
        matches = self._detections.index[
            self._detections["candidate_id"].astype(str) == self._current_candidate_id
        ].tolist()
        return matches[0] if matches else None

    def _load_card(self, candidate_id: str | None) -> None:
        """Показать карточку выбранного узелка (одна запись = строка + метка + эксперт)."""
        self._updating_card = True
        if not candidate_id or self._detections.empty:
            self.lbl_card_title.setText("Карточка не выбрана: выберите строку таблицы или метку на срезе.")
            self.lbl_card_raw.setText("Исходные данные DPN-26: —")
            self._set_card_editing_enabled(False)
            self._updating_card = False
            return
        row_idx = self._current_card_row()
        if row_idx is None:
            self._updating_card = False
            return
        r = self._detections.iloc[row_idx]
        cid = str(r["candidate_id"])
        source = str(r.get("source") or SOURCE_DPN26)
        self.lbl_card_title.setText(f"Карточка узелка {cid} | Источник: {source}")
        if source == SOURCE_PHYSICIAN:
            self.lbl_card_raw.setText(
                f"Исходные данные DPN-26: отсутствуют (добавлен врачом) | "
                f"Координаты X/Y/Z, мм: {self._fmt_num(r.get('coordX'), 1)} / "
                f"{self._fmt_num(r.get('coordY'), 1)} / {self._fmt_num(r.get('coordZ'), 1)}"
            )
        else:
            self.lbl_card_raw.setText(
                f"DPN-26: оценка {self._fmt_num(r.get('score'), 4)}, размер {self._fmt_num(r.get('diameter_mm'))} мм | "
                f"Координаты X/Y/Z, мм: {self._fmt_num(r.get('coordX'), 1)} / "
                f"{self._fmt_num(r.get('coordY'), 1)} / {self._fmt_num(r.get('coordZ'), 1)}"
            )
        self.card_status.set_current_code(str(r.get("review_status", "pending")))
        diameter = r.get("physician_diameter_mm")
        try:
            diam_val = float(diameter)
            self.card_diameter.setValue(diam_val if np.isfinite(diam_val) else 0.0)
        except (TypeError, ValueError):
            self.card_diameter.setValue(0.0)
        self.card_type.set_current_code(r.get("nodule_type"))
        self.card_subsolid.set_current_code(r.get("subsolid_features"))
        self.card_comment.blockSignals(True)
        self.card_comment.setText(str(r.get("physician_comment") or ""))
        self.card_comment.blockSignals(False)
        self.chk_card_leading.setChecked(bool(r.get("is_leading")))
        self._set_card_editing_enabled(True)
        self._updating_card = False

    def _on_card_field_changed(self, *_args: Any) -> None:
        if self._updating_card:
            return
        row_idx = self._current_card_row()
        if row_idx is None:
            return
        updates = {
            "review_status": self.card_status.current_code(),
            "physician_diameter_mm": self.card_diameter.value() if self.card_diameter.value() > 0 else None,
            "nodule_type": self.card_type.current_code(),
            "subsolid_features": self.card_subsolid.current_code(),
        }
        significant = False
        for key, value in updates.items():
            old = self._detections.iloc[row_idx].get(key)
            if key == "physician_diameter_mm":
                try:
                    old = None if old is None or not np.isfinite(float(old)) else float(old)
                except (TypeError, ValueError):
                    old = None
            if old != value:
                significant = True
            self._detections.iloc[row_idx, self._detections.columns.get_loc(key)] = value
        # При изменении подтверждённого набора/измерений предыдущий выбор ведущего
        # узелка перестаёт быть актуальным — врач указывает его заново при необходимости.
        if significant:
            self._detections["is_leading"] = False
        self._ensure_candidate_columns()
        self._refresh_leading_combo()
        self._update_summary()
        self._fill_table()
        self._render_view()
        self._evaluate_expert()

    def _on_card_comment_changed(self, text: str) -> None:
        if self._updating_card:
            return
        row_idx = self._current_card_row()
        if row_idx is None:
            return
        self._detections.iloc[row_idx, self._detections.columns.get_loc("physician_comment")] = text
        self._updating_table = True
        if 0 <= row_idx < self.table.rowCount():
            self.table.item(row_idx, 8).setText(text)
        self._updating_table = False

    def _set_leading_card(self, candidate_id: str | None) -> None:
        if self._updating_leading:
            return
        self._detections["is_leading"] = False
        if candidate_id and not self._detections.empty:
            accepted = self._detections["review_status"] == "accepted"
            matches = self._detections.index[
                accepted & (self._detections["candidate_id"].astype(str) == candidate_id)
            ].tolist()
            if matches:
                self._detections.iloc[matches[0], self._detections.columns.get_loc("is_leading")] = True
        self._updating_card = True
        self.chk_card_leading.setChecked(
            bool(candidate_id) and self._current_candidate_id == candidate_id
        )
        self._updating_card = False
        self._refresh_leading_combo()
        self._update_summary()
        self._fill_table()
        self._render_view()
        self._evaluate_expert()

    def _on_card_leading_toggled(self, checked: bool) -> None:
        if self._updating_card:
            return
        cid = self._current_candidate_id if checked else None
        self._set_leading_card(cid)

    def _leading_candidate_id(self) -> str | None:
        if self._detections.empty or "is_leading" not in self._detections.columns:
            return None
        matches = self._detections.index[self._detections["is_leading"].astype(bool)].tolist()
        return str(self._detections.iloc[matches[0]]["candidate_id"]) if matches else None

    def _refresh_leading_combo(self) -> None:
        confirmed = (
            self._detections[self._detections["review_status"] == "accepted"]
            if not self._detections.empty else self._detections
        )
        items: list[tuple[str, str | None]] = [("Не указан", None)]
        for _, r in confirmed.iterrows():
            cid = str(r["candidate_id"])
            diam = self._fmt_num(r.get("physician_diameter_mm"))
            items.append((f"{cid} ({diam} мм)", cid))
        current = self._leading_candidate_id()
        self._updating_leading = True
        self.expert_leading.set_items(items)
        self.expert_leading.set_current_code(current)
        self._updating_leading = False

    def _on_leading_combo_changed(self, *_args: Any) -> None:
        if self._updating_leading:
            return
        self._set_leading_card(self.expert_leading.current_code())

    # ---------------------------------------------------------------- Добавление узелка врачом
    def _on_add_nodule_toggled(self, checked: bool) -> None:
        self._adding_nodule = bool(checked)
        self.slice_label.set_point_picking(self._adding_nodule)
        if self._adding_nodule:
            if self._volume_zyx is None or self._case is None:
                self.btn_add_nodule.blockSignals(True)
                self.btn_add_nodule.setChecked(False)
                self.btn_add_nodule.blockSignals(False)
                self._adding_nodule = False
                self.slice_label.set_point_picking(False)
                QMessageBox.information(self, "Добавить узелок", "Сначала загрузите исследование КТ.")
                return
            self._set_status(
                "Режим добавления: укажите точку на срезе КТ для узелка, пропущенного детектором.",
                error=False,
            )
        else:
            self._set_status("Режим добавления выключен.", error=False)

    def _on_slice_clicked(self, display_x: float, display_y: float) -> None:
        if not self._adding_nodule or self._volume_zyx is None or self._case is None:
            return
        size = self.slice_label.contentsRect().size()
        geom = compute_slice_geometry(
            self._volume_zyx.shape, self._plane,
            max(360, size.width() - 4), max(360, size.height() - 4),
        )
        voxel = display_xy_to_voxel_zyx(
            display_x, display_y, geom, self._plane, self._slice_index, self._volume_zyx.shape
        )
        self.btn_add_nodule.setChecked(False)
        self._add_manual_card(voxel)

    def _add_manual_card(self, voxel_zyx: Any) -> str:
        """Создать карточку находки, добавленной врачом (без оценки DPN-26)."""
        if self._case is None:
            raise RuntimeError("Исследование КТ не загружено")
        meta = self._case.meta
        voxel = np.asarray(voxel_zyx, dtype=np.float64).reshape(3)
        origin = np.asarray(meta["origin"], dtype=np.float64)
        spacing = np.asarray(meta["spacing"], dtype=np.float64)
        direction = np.asarray(meta.get("direction", np.eye(3)), dtype=np.float64)
        world = origin + (voxel * spacing) @ direction.T
        existing = set(self._detections["candidate_id"].astype(str)) if not self._detections.empty else set()
        num = 1
        while f"m{num}" in existing:
            num += 1
        cid = f"m{num}"
        row = {
            "candidate_id": cid,
            "source": SOURCE_PHYSICIAN,
            "review_status": "accepted",
            "score": np.nan,
            "diameter_mm": np.nan,
            "physician_diameter_mm": np.nan,
            "nodule_type": None,
            "subsolid_features": None,
            "physician_comment": "",
            "is_leading": False,
            "coordZ": float(world[0]), "coordY": float(world[1]), "coordX": float(world[2]),
            "z_voxel": float(voxel[0]), "y_voxel": float(voxel[1]), "x_voxel": float(voxel[2]),
        }
        self._detections["is_leading"] = False
        self._detections = pd.concat([self._detections, pd.DataFrame([row])], ignore_index=True)
        self._ensure_candidate_columns()
        self._current_candidate_id = cid
        self._update_summary()
        self._fill_table()
        self._jump_to_candidate(cid)
        self._set_status(
            f"Добавлена карточка {cid} (источник «Добавлен врачом»). "
            "Заполните подтверждённый размер и тип узелка в карточке.",
            error=False,
        )
        self._evaluate_expert()
        return cid

    # ---------------------------------------------------------------- Просмотр срезов
    def _reset_plane_and_slice(self) -> None:
        if self._volume_zyx is None:
            return
        self.combo_plane.blockSignals(True)
        self.combo_plane.setCurrentIndex(0)
        self.combo_plane.blockSignals(False)
        self._plane = "axial"
        self._slice_index = self._volume_zyx.shape[0] // 2
        self._slice_slider_range()
        self.slice_slider.setValue(self._slice_index)
        self._render_view()

    def _slice_slider_range(self) -> None:
        if self._volume_zyx is None:
            return
        axis = PLANE_AXIS[self._plane]
        maximum = max(0, self._volume_zyx.shape[axis] - 1)
        self.slice_slider.blockSignals(True)
        self.slice_slider.setRange(0, maximum)
        self.slice_slider.blockSignals(False)
        self._slice_index = min(self._slice_index, maximum)
        self.slice_slider.setValue(self._slice_index)
        if self._fullscreen_dialog is not None:
            self._fullscreen_dialog._sync_slider_range()
            self._fullscreen_dialog.combo_plane.blockSignals(True)
            idx = self._fullscreen_dialog.combo_plane.findData(self._plane)
            if idx >= 0:
                self._fullscreen_dialog.combo_plane.setCurrentIndex(idx)
            self._fullscreen_dialog.combo_plane.blockSignals(False)

    def _on_plane_changed(self) -> None:
        old_plane = self._plane
        new_plane = str(self.combo_plane.currentData())
        if self._volume_zyx is None:
            self._plane = new_plane
            return
        from app.core.viewer import slice_world_center

        old_center = slice_world_center(self._case.meta, old_plane, self._slice_index, self._volume_zyx.shape)
        self._plane = new_plane
        axis = PLANE_AXIS[self._plane]
        meta = self._case.meta
        # Проецируем физический центр прежнего среза на новую ось.
        origin = np.asarray(meta["origin"], dtype=np.float64)
        spacing = np.asarray(meta["spacing"], dtype=np.float64)
        direction = np.asarray(meta.get("direction", np.eye(3)), dtype=np.float64)
        voxel = (np.linalg.inv(direction) @ (old_center - origin)) / spacing
        if bool(meta.get("isflip", False)):
            orig_shape = np.asarray(meta["original_shape"], dtype=np.float64)
            voxel[1] = orig_shape[1] - voxel[1]
            voxel[2] = orig_shape[2] - voxel[2]
        self._slice_index = int(np.clip(round(voxel[axis]), 0, self._volume_zyx.shape[axis] - 1))
        self._slice_slider_range()
        self.slice_slider.setValue(self._slice_index)
        self._render_view()

    def _on_slice_changed(self, value: int) -> None:
        self._slice_index = int(value)
        self._render_view()

    def _reset_window(self) -> None:
        self.spin_width.setValue(int(DEFAULT_LUNG_WINDOW_WIDTH))
        self.spin_level.setValue(int(DEFAULT_LUNG_WINDOW_LEVEL))
        self._render_view()

    def _candidate_records(self) -> list[dict[str, Any]]:
        if self._detections.empty:
            return []
        return self._detections.to_dict(orient="records")

    def _render_view(self) -> None:
        if self._volume_zyx is None or self._case is None:
            return
        meta = self._case.meta
        candidates = self._candidate_records()
        shape = self._volume_zyx.shape
        ticks = candidate_slices(candidates, meta, self._plane, shape)
        self.slice_slider.set_candidate_slices(ticks)
        max_idx = shape[PLANE_AXIS[self._plane]] - 1
        self.lbl_slice.setText(f"Срез: {self._slice_index} из {max_idx}")
        if not candidates:
            self.lbl_ticks.setText("Жёлтые метки на шкале — срезы с кандидатами.")
        elif self._show_markers:
            self.lbl_ticks.setText(f"Жёлтые метки на шкале — срезы с кандидатами ({len(ticks)} из {max_idx + 1}).")
        else:
            self.lbl_ticks.setText(f"Метки кандидатов скрыты (кандидатов: {len(candidates)}).")
        size = self.slice_label.contentsRect().size()
        pixmap, markers = render_slice_pixmap(
            self._volume_zyx, meta, candidates, self._plane, self._slice_index,
            level=self.spin_level.value(), width=self.spin_width.value(),
            target_width=max(360, size.width() - 4),
            target_height=max(360, size.height() - 4),
            show_markers=self._show_markers,
        )
        self.slice_label.markers = markers
        self.slice_label.setPixmap(pixmap)
        if self._fullscreen_dialog is not None:
            self._fullscreen_dialog.render_view()
        # Проверка контраста в реальных HU (защита от «чёрного среза»).
        from app.core.viewer import plane_slice_2d
        stats = default_hu_window_stats(plane_slice_2d(self._volume_zyx, self._plane, self._slice_index))
        if stats["display_mean"] < 3.0 and stats["display_std"] < 3.0:
            self.lbl_ticks.setText(self.lbl_ticks.text() + " Внимание: срез почти чёрный — проверьте окно и уровень.")

    def _jump_to_candidate(self, candidate_id: str) -> None:
        if self._detections.empty:
            return
        matches = self._detections.index[self._detections["candidate_id"] == candidate_id].tolist()
        if not matches:
            return
        cand = self._detections.loc[matches[0]].to_dict()
        self._current_candidate_id = candidate_id
        self._load_card(candidate_id)
        if self._volume_zyx is None or self._case is None:
            self._highlight_row(candidate_id)
            return
        meta = self._case.meta
        shape = self._volume_zyx.shape
        slices = candidate_slices([cand], meta, self._plane, shape)
        if slices:
            world = np.array([float(cand["coordZ"]), float(cand["coordY"]), float(cand["coordX"])])
            if np.all(np.isfinite(world)):
                voxel = world_to_original_voxel(world, meta)[0]
                target = int(np.clip(round(voxel[PLANE_AXIS[self._plane]]), 0, shape[PLANE_AXIS[self._plane]] - 1))
                best = min(slices, key=lambda s: abs(s - target))
                self.slice_slider.setValue(best)
        self._highlight_row(candidate_id)
        if self._fullscreen_dialog is not None:
            self._fullscreen_dialog._refresh_candidates()
        self._render_view()

    # ---------------------------------------------------------------- Экспертный модуль
    def _expert_inputs(self) -> dict[str, Any]:
        """Входные данные уровня исследования (один раз на КТ, без дублирования полей карточек)."""
        confirmed = (
            int((self._detections["review_status"] == "accepted").sum())
            if not self._detections.empty else 0
        )
        return {
            "nodule_count": confirmed,
            "age_years": self.expert_age.value() if self.expert_age.value() > 0 else None,
            "risk_level": self.expert_risk.current_code(),
            "leading_candidate_id": self._leading_candidate_id(),
            "lung_cancer_screening": self.chk_screening.isChecked(),
            "known_primary_cancer": self.chk_primary.isChecked(),
            "immunocompromised": self.chk_immuno.isChecked(),
            "review_complete": self.chk_review_complete.isChecked(),
        }

    def _result_signature(self) -> str:
        """Подпись актуального расчёта: экран и PDF обязаны использовать один результат."""
        card_keys = (
            "candidate_id", "source", "review_status", "physician_diameter_mm",
            "nodule_type", "subsolid_features", "is_leading",
            "coordX", "coordY", "coordZ",
        )
        cards: list[dict[str, Any]] = []
        if not self._detections.empty:
            for _, r in self._detections.iterrows():
                record: dict[str, Any] = {}
                for key in card_keys:
                    val = r.get(key)
                    if val is None or (isinstance(val, float) and not np.isfinite(val)):
                        val = None
                    elif hasattr(val, "item"):
                        val = val.item()
                    record[key] = val
                cards.append(record)
        state = {"cards": cards, "study": self._expert_inputs()}
        blob = json.dumps(state, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:12]

    def _evaluate_expert(self) -> None:
        """Пересчитать вывод по актуальным карточкам без повторного запуска DPN-26."""
        self._ensure_candidate_columns()
        inputs = self._expert_inputs()
        result = evaluate_study(
            cards=self._candidate_records(),
            age_years=inputs["age_years"],
            risk_level=inputs["risk_level"],
            lung_cancer_screening=inputs["lung_cancer_screening"],
            known_primary_cancer=inputs["known_primary_cancer"],
            immunocompromised=inputs["immunocompromised"],
            leading_candidate_id=inputs["leading_candidate_id"],
            review_complete=inputs["review_complete"],
        )
        self._expert_result = localize_rule_result(result)
        self._expert_signature = self._result_signature()
        self._show_expert_result()

    def _on_study_input_changed(self, *_args: Any) -> None:
        self._evaluate_expert()

    def _show_expert_result(self) -> None:
        r = self._expert_result or {}
        lines = [f"Характер вывода: {r.get('conclusion_label', 'Предварительный вывод')}"]
        lines.append(f"Статус: {r.get('status', '—')}")
        if r.get("raw_status") == "recommendation":
            lines.append(f"Рекомендация: {r.get('recommendation', '')}")
            lines.append(f"Сработавшее правило: {r.get('rule_id', '')} — {r.get('rule_name', '')}")
        else:
            lines.append("Окончательная рекомендация не сформирована.")
        lines.append(f"Объяснение: {r.get('explanation', '')}")
        if r.get("missing_card_fields"):
            lines.append("Недостающие поля карточек: " + ", ".join(
                f"Карточка {m['candidate_id']}: {m['field']}" for m in r["missing_card_fields"]
            ))
        if r.get("missing_fields"):
            lines.append("Недостающие данные: " + ", ".join(r["missing_fields"]))
        if r.get("warnings"):
            lines.append("Предупреждения: " + "; ".join(r["warnings"]))
        source = r.get("source", {})
        lines.append(f"Источник правил: {source.get('guideline_id', '')}, версия: {source.get('guideline_version', '')}")
        lines.append(f"Подпись расчёта (экран = PDF): {self._expert_signature}")
        self.txt_expert.setPlainText("\n".join(lines))

    # ---------------------------------------------------------------- Отчёт
    def _create_report(self) -> None:
        if self._case is None:
            QMessageBox.information(self, "Отчёт", "Сначала выполните анализ КТ.")
            return
        # Перед выгрузкой всегда пересчитываем вывод: исключаем старую рекомендацию
        # при новых измерениях. Экран и PDF используют один и тот же результат.
        self._evaluate_expert()
        expert = self._expert_result
        study_date = "Не указана"
        try:
            study_date = datetime.fromtimestamp(Path(self._case.source_path).stat().st_mtime).strftime("%d.%m.%Y")
        except OSError:
            pass
        payload = build_report_payload(
            source_path=self._case.source_path,
            source_format=self._case.source_format,
            case_id=self._case.case_id,
            study_date=study_date,
            generated_at=datetime.now().astimezone().strftime("%d.%m.%Y %H:%M:%S"),
            checkpoint_meta=self._artifacts_meta,
            detections=self._candidate_records(),
            expert_inputs=self._expert_inputs(),
            expert_result=expert,
            disclaimer=DISCLAIMER,
            limitations=LIMITATIONS,
            result_signature=self._expert_signature,
        )
        try:
            pdf = build_report_pdf(payload)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Сформировать PDF-отчёт", f"Не удалось сформировать отчёт: {exc}")
            return
        default_name = f"отчёт_{self._case.case_id}.pdf"
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить PDF-отчёт", default_name, "PDF (*.pdf)")
        if not path:
            return
        try:
            Path(path).write_bytes(pdf)
        except OSError as exc:
            QMessageBox.critical(self, "Сформировать PDF-отчёт", f"Не удалось сохранить файл: {exc}")
            return
        self.statusBar().showMessage(f"PDF-отчёт сохранён: {path}", 8000)
        QMessageBox.information(self, "Отчёт", f"PDF-отчёт сохранён:\n{path}")
