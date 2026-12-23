"""Графическое приложение Windows (PySide6) для модуля экспертной системы."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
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
from app.core.fleischner import evaluate_fleischner, localize_rule_result
from app.core.mhd import resolve_mhd_data_file
from app.core.report import build_report_payload, build_report_pdf
from app.core.viewer import (
    candidate_slices,
    default_hu_window_stats,
    Marker,
    PLANE_AXIS,
    PLANE_LABELS,
    render_slice_pixmap,
    STATUS_COLORS,
    STATUS_LABELS,
)

STATUS_OPTIONS = ["не проверен", "подтверждён", "отклонён"]
STATUS_KEYS = ["pending", "accepted", "rejected"]
LIMITATIONS = [
    "Исследовательский прототип; не является медицинским изделием и не ставит диагноз.",
    "Оценка модели DeepLung DPN-26 не является вероятностью рака или диагнозом.",
    "Модель обучена и оценивалась на LUNA16; переносимость на другие данные не доказана.",
    "Экспертный модуль реализует только 11 правил локального LNDB Fleischner v1 (2017).",
    "При неполных данных или вне области применения рекомендация не формируется.",
    "Все подтверждения, измерения и выводы требуют проверки врачом.",
]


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
    """Просмотр среза с обработкой нажатия на отметку кандидата."""

    marker_clicked = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.markers: list[Marker] = []
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(360, 360)
        self.setStyleSheet("background-color: #10141a; border: 1px solid #2c3541; border-radius: 4px;")

    def mousePressEvent(self, event) -> None:  # noqa: N802
        pos = event.position().toPoint()
        best: Marker | None = None
        best_dist = float("inf")
        for marker in self.markers:
            dist = float(np.hypot(pos.x() - marker.x, pos.y() - marker.y))
            if dist <= marker.radius + 8 and dist < best_dist:
                best, best_dist = marker, dist
        if best is not None:
            self.marker_clicked.emit(best.candidate_id)
        super().mousePressEvent(event)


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
        for label, _code in items:
            self.addItem(label)
        self._codes = [code for _label, code in items]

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


class DesktopWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Модуль экспертной системы")
        self.setMinimumSize(1024, 700)
        self.resize(1360, 820)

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
        self._updating_table = False

        self._build_ui()
        self._set_running(False)

    # ---------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 6)
        root.setSpacing(6)

        banner = QLabel(
            "Исследовательский прототип. Результат не является медицинским диагнозом "
            "и требует проверки врачом. Оценка модели — не вероятность рака."
        )
        banner.setWordWrap(True)
        banner.setStyleSheet(
            "background-color: #fff4e5; color: #8a4b08; border: 1px solid #f0c891; "
            "border-radius: 4px; padding: 5px 8px; font-weight: 600;"
        )
        root.addWidget(banner)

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

        self.statusBar().showMessage("Готово. Выберите файл КТ в формате .mhd.")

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
        self.path_edit.setPlaceholderText("Путь к файлу КТ (.mhd), например C:\\...\\scan.mhd")
        self.path_edit.returnPressed.connect(self._validate_selected_path)
        self.btn_browse = QPushButton("Выбрать файл .mhd")
        self.btn_browse.clicked.connect(self._browse_mhd)
        row1.addWidget(self.path_edit, 1)
        row1.addWidget(self.btn_browse)
        fl.addLayout(row1)

        row2 = QHBoxLayout()
        self.btn_run = QPushButton("Запустить анализ")
        self.btn_run.setObjectName("primary")
        self.btn_run.clicked.connect(lambda: self._start_analysis(repeat=False))
        self.btn_repeat = QPushButton("Повторить анализ")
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
        self.lbl_ticks = QLabel("Жёлтые метки на шкале — срезы с кандидатами.")
        self.lbl_ticks.setStyleSheet("color: #666; font-size: 10px;")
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
        self.btn_reset_window.clicked.connect(self._reset_window)
        win_row.addWidget(self.btn_reset_window)
        vl.addLayout(win_row)

        self.slice_label = ClickableSliceLabel()
        self.slice_label.setText("Запустите анализ, чтобы просмотреть срезы КТ")
        self.slice_label.marker_clicked.connect(self._jump_to_candidate)
        vl.addWidget(self.slice_label, 1)
        self.lbl_legend = QLabel(
            "Цвет меток: жёлтый — не проверен, зелёный — подтверждён, красный — отклонён. "
            "Нажмите на метку или строку списка для перехода к кандидату."
        )
        self.lbl_legend.setWordWrap(True)
        self.lbl_legend.setStyleSheet("color: #555; font-size: 10px;")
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

        # --- Список кандидатов ---
        cand_box = QGroupBox("Список кандидатов")
        cl = QVBoxLayout(cand_box)
        cl.setSpacing(4)
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels([
            "ID", "Статус", "Оценка модели", "Размер модели, мм",
            "Размер (врач), мм", "X / Y / Z, мм", "Комментарий", "Переход",
        ])
        self.table.horizontalHeader().setStretchLastSection(False)
        header = self.table.horizontalHeader()
        for col, width in enumerate([42, 110, 85, 95, 100, 145, 150, 62]):
            self.table.setColumnWidth(col, width)
        self.table.setMinimumHeight(170)
        self.table.setMaximumHeight(230)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.DoubleClicked | QTableWidget.SelectedClicked)
        self.table.cellChanged.connect(self._on_cell_changed)
        self.table.cellClicked.connect(self._on_cell_clicked)
        cl.addWidget(self.table)
        lay.addWidget(cand_box)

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
        hint = QLabel(
            "Введите клинические признаки. При недостатке данных или вне области применения "
            "окончательная рекомендация не формируется."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #555; font-size: 10px;")
        el.addWidget(hint)

        grid = QGridLayout()
        grid.setSpacing(5)
        self.expert_type = ExpertComboBox([("(не выбрано)", None), ("Солидный", "solid"), ("Субсолидный", "subsolid")])
        self.expert_count = ExpertComboBox([("(не выбрано)", None), ("Одиночный", "single"), ("Множественные", "multiple")])
        self.expert_size = SizeSpinBox()
        self.expert_risk = ExpertComboBox([("(не выбрано)", None), ("Низкий", "low"), ("Высокий", "high")])
        self.expert_subsolid = ExpertComboBox([
            ("(не выбрано)", None),
            ("Чистое матовое стекло", "ground_glass"),
            ("Частично солидный", "part_solid"),
        ])
        self.expert_age = ExpertSpinBox()

        grid.addWidget(QLabel("Тип узелка:"), 0, 0)
        grid.addWidget(self.expert_type, 0, 1)
        grid.addWidget(QLabel("Число узелков:"), 0, 2)
        grid.addWidget(self.expert_count, 0, 3)
        grid.addWidget(QLabel("Размер узелка, мм:"), 1, 0)
        grid.addWidget(self.expert_size, 1, 1)
        grid.addWidget(QLabel("Уровень риска (солидный):"), 1, 2)
        grid.addWidget(self.expert_risk, 1, 3)
        grid.addWidget(QLabel("Признак (одиночный субсолидный):"), 2, 0)
        grid.addWidget(self.expert_subsolid, 2, 1)
        grid.addWidget(QLabel("Возраст, лет:"), 2, 2)
        grid.addWidget(self.expert_age, 2, 3)
        el.addLayout(grid)

        excl = QHBoxLayout()
        self.chk_screening = QCheckBox("Скрининг рака лёгкого")
        self.chk_primary = QCheckBox("Известная первичная опухоль")
        self.chk_immuno = QCheckBox("Иммуносупрессия")
        excl.addWidget(self.chk_screening)
        excl.addWidget(self.chk_primary)
        excl.addWidget(self.chk_immuno)
        el.addLayout(excl)

        self.btn_expert = QPushButton("Рассчитать экспертный вывод")
        self.btn_expert.clicked.connect(self._evaluate_expert)
        el.addWidget(self.btn_expert)
        lay.addWidget(expert_box)

        # --- Результат экспертного модуля ---
        res_box = QGroupBox("Результат экспертного модуля")
        rl = QVBoxLayout(res_box)
        self.txt_expert = QPlainTextEdit()
        self.txt_expert.setReadOnly(True)
        self.txt_expert.setMaximumHeight(160)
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

    # ---------------------------------------------------------------- Файл КТ
    def _browse_mhd(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Выбрать файл КТ MetaImage", "", "Файлы MetaImage (*.mhd);;Все файлы (*)"
        )
        if path:
            self.path_edit.setText(path)
        self._validate_selected_path()

    def _validate_selected_path(self) -> Path | None:
        raw = self.path_edit.text().strip().strip('"')
        if not raw:
            self._set_status("Файл КТ не выбран.", error=False)
            return None
        try:
            header = resolve_mhd_data_file(raw)
        except (ValueError, FileNotFoundError) as exc:
            self._set_status(str(exc), error=True)
            self.statusBar().showMessage("Проверьте файл данных КТ.")
            return None
        info = ""
        if header.dim_size_xyz is not None:
            info = f" | размер {header.dim_size_xyz[0]}×{header.dim_size_xyz[1]}×{header.dim_size_xyz[2]}"
        self._set_status(
            f"Файл выбран: {header.mhd_path.name}. Данные найдены: {header.data_file_name}"
            f"{' (сжатый)' if header.compressed else ''}{info}.",
            error=False,
        )
        self.btn_run.setEnabled(True)
        return header.mhd_path

    def _set_status(self, text: str, *, error: bool = False) -> None:
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet(f"color: {'#a61c1c' if error else '#2d5a3d'}; font-size: 11px;")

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
        self._worker = AnalysisWorker(source, self._inference_params(), self._device(), self)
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
        try:
            self._image = sitk.ReadImage(case.source_path)
            self._volume_zyx = sitk.GetArrayFromImage(self._image)
        except Exception as exc:  # noqa: BLE001
            self._on_analysis_failed(f"Не удалось прочитать исходный КТ для просмотра: {exc}")
            return
        self._current_candidate_id = None
        self._expert_result = None
        self.txt_expert.setPlainText("Экспертный вывод не рассчитывался.")
        self._update_summary()
        self._fill_table()
        self._reset_plane_and_slice()
        self._set_running(False)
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
        n = len(self._detections)
        if self._detections.empty:
            self.lbl_summary.setText("Кандидатов не обнаружено. Требуется проверка специалистом.")
        else:
            self.lbl_summary.setText(
                f"Обнаружено кандидатов: {n}. Для каждого указаны расположение, "
                "предварительный размер и оценка модели. Требуется проверка специалистом."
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

    # ---------------------------------------------------------------- Таблица кандидатов
    def _ensure_candidate_columns(self) -> None:
        if self._detections.empty:
            self._detections = pd.DataFrame(columns=[
                "candidate_id", "review_status", "score", "diameter_mm",
                "physician_diameter_mm", "physician_comment",
                "coordX", "coordY", "coordZ", "z_voxel", "y_voxel", "x_voxel",
            ])
        for col, default in [
            ("review_status", "pending"),
            ("physician_diameter_mm", None),
            ("physician_comment", ""),
        ]:
            if col not in self._detections.columns:
                self._detections[col] = default
        self._detections["review_status"] = self._detections["review_status"].fillna("pending")
        self._detections["physician_comment"] = self._detections["physician_comment"].fillna("")
        self._detections["physician_diameter_mm"] = pd.to_numeric(
            self._detections["physician_diameter_mm"], errors="coerce"
        ).fillna(self._detections["diameter_mm"].astype(float))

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
            self.table.setCellWidget(row_idx, 1, combo)
            combo.currentIndexChanged.connect(
                lambda _i, idx=row_idx: self._update_status_for_row(idx)
            )

            for col, value, editable in [
                (2, f"{float(r.get('score', 0)):.4f}", False),
                (3, f"{float(r.get('diameter_mm', 0)):.2f}", False),
                (4, f"{float(r.get('physician_diameter_mm') or 0):.2f}", True),
                (5, f"{float(r.get('coordX', 0)):.1f} / {float(r.get('coordY', 0)):.1f} / {float(r.get('coordZ', 0)):.1f}", False),
                (6, str(r.get("physician_comment", "") or ""), True),
            ]:
                it = QTableWidgetItem(value)
                it.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled | (Qt.ItemIsEditable if editable else Qt.NoItemFlags))
                self.table.setItem(row_idx, col, it)

            btn = QPushButton("К срезу")
            btn.clicked.connect(lambda _checked=False, cid_=cid: self._jump_to_candidate(cid_))
            self.table.setCellWidget(row_idx, 7, btn)
        self.table.blockSignals(False)
        self._updating_table = False
        self._highlight_row(self._current_candidate_id)

    def _update_status_for_row(self, row_idx: int) -> None:
        if self._updating_table or row_idx >= len(self._detections):
            return
        combo = self.table.cellWidget(row_idx, 1)
        if combo is None:
            return
        self._detections.iloc[row_idx, self._detections.columns.get_loc("review_status")] = combo.current_code()
        self._update_summary()
        self._render_view()

    def _on_cell_changed(self, row: int, col: int) -> None:
        if self._updating_table or row >= len(self._detections):
            return
        item = self.table.item(row, col)
        if item is None:
            return
        if col == 4:
            try:
                val = float(item.text().replace(",", "."))
                if val < 0:
                    raise ValueError
            except ValueError:
                self._updating_table = True
                item.setText(f"{float(self._detections.iloc[row]['physician_diameter_mm']):.2f}")
                self._updating_table = False
                return
            self._detections.iloc[row, self._detections.columns.get_loc("physician_diameter_mm")] = val
            self._render_view()
        elif col == 6:
            self._detections.iloc[row, self._detections.columns.get_loc("physician_comment")] = item.text()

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
        self.lbl_ticks.setText(
            f"Жёлтые метки на шкале — срезы с кандидатами ({len(ticks)} из {max_idx + 1})."
            if candidates else "Жёлтые метки на шкале — срезы с кандидатами."
        )
        size = self.slice_label.size()
        pixmap, markers = render_slice_pixmap(
            self._volume_zyx, meta, candidates, self._plane, self._slice_index,
            level=self.spin_level.value(), width=self.spin_width.value(),
            target_width=max(360, size.width()), target_height=max(360, size.height()),
        )
        self.slice_label.markers = markers
        self.slice_label.setPixmap(pixmap)
        # Проверка контраста в реальных HU (защита от «чёрного среза»).
        from app.core.viewer import plane_slice_2d
        stats = default_hu_window_stats(plane_slice_2d(self._volume_zyx, self._plane, self._slice_index))
        if stats["display_mean"] < 3.0 and stats["display_std"] < 3.0:
            self.lbl_ticks.setText(self.lbl_ticks.text() + " Внимание: срез почти чёрный — проверьте окно и уровень.")

    def _jump_to_candidate(self, candidate_id: str) -> None:
        if self._volume_zyx is None or self._case is None or self._detections.empty:
            return
        matches = self._detections.index[self._detections["candidate_id"] == candidate_id].tolist()
        if not matches:
            return
        cand = self._detections.loc[matches[0]].to_dict()
        self._current_candidate_id = candidate_id
        meta = self._case.meta
        shape = self._volume_zyx.shape
        slices = candidate_slices([cand], meta, self._plane, shape)
        if slices:
            world = np.array([float(cand["coordZ"]), float(cand["coordY"]), float(cand["coordX"])])
            voxel = world_to_original_voxel(world, meta)[0]
            target = int(np.clip(round(voxel[PLANE_AXIS[self._plane]]), 0, shape[PLANE_AXIS[self._plane]] - 1))
            best = min(slices, key=lambda s: abs(s - target))
            self.slice_slider.setValue(best)
        self._highlight_row(candidate_id)
        self._render_view()

    # ---------------------------------------------------------------- Экспертный модуль
    def _expert_inputs(self) -> dict[str, Any]:
        return {
            "nodule_type": self.expert_type.current_code(),
            "nodule_count": self.expert_count.current_code(),
            "size_mm": self.expert_size.value() if self.expert_size.value() > 0 else None,
            "risk_level": self.expert_risk.current_code(),
            "subsolid_features": self.expert_subsolid.current_code(),
            "age_years": self.expert_age.value() if self.expert_age.value() > 0 else None,
            "lung_cancer_screening": self.chk_screening.isChecked(),
            "known_primary_cancer": self.chk_primary.isChecked(),
            "immunocompromised": self.chk_immuno.isChecked(),
        }

    def _evaluate_expert(self) -> None:
        result = evaluate_fleischner(self._expert_inputs())
        self._expert_result = localize_rule_result(result)
        self._show_expert_result()

    def _show_expert_result(self) -> None:
        r = self._expert_result or {}
        lines = [f"Статус: {r.get('status', '—')}"]
        if r.get("raw_status") == "recommendation":
            lines.append(f"Рекомендация: {r.get('recommendation', '')}")
            lines.append(f"Сработавшее правило: {r.get('rule_id', '')} — {r.get('rule_name', '')}")
        else:
            lines.append("Окончательная рекомендация не сформирована.")
        lines.append(f"Объяснение: {r.get('explanation', '')}")
        if r.get("missing_fields"):
            lines.append("Недостающие данные: " + ", ".join(r["missing_fields"]))
        if r.get("warnings"):
            lines.append("Предупреждения: " + "; ".join(r["warnings"]))
        source = r.get("source", {})
        lines.append(f"Источник правил: {source.get('guideline_id', '')}, версия: {source.get('guideline_version', '')}")
        self.txt_expert.setPlainText("\n".join(lines))

    # ---------------------------------------------------------------- Отчёт
    def _create_report(self) -> None:
        if self._case is None:
            QMessageBox.information(self, "Отчёт", "Сначала выполните анализ КТ.")
            return
        expert = self._expert_result or localize_rule_result(evaluate_fleischner(self._expert_inputs()))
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
