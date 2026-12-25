"""Снимки реального интерфейса PySide6 для главы 4.

Запуск: python research\\chapter4\\capture_ui_screenshots.py

Анализ DPN-26 выполняется один раз по схеме из tests/test_e2e_desktop.py
(QApplication + AnalysisWorker в QThread + QEventLoop) и сохраняется в кэш
без абсолютных путей пользователя. Повторный запуск скрипта использует кэш
и не запускает инференс повторно. Затем(result кэша) загружается в
реальное окно DesktopWindow и снимаются виджеты через QWidget.grab().
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QGroupBox, QScrollArea

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent
DEEPLUNG = WORKSPACE / "DeepLung"
CHAPTER4 = Path(__file__).resolve().parent
SHOTS = CHAPTER4 / "screenshots"
CACHE = CHAPTER4 / "dpn26_analysis_cache.json"

for p in (str(ROOT), str(DEEPLUNG)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.core.analysis_worker import AnalysisWorker
from app.core.config import DEFAULT_INFERENCE
from app.core.deeplung_runner import world_to_original_voxel
from app.core.viewer import PLANE_LABELS
from app.ui.desktop_app import DesktopWindow

# Обезличенная КТ LUNA16 (только Series Instance UID, без данных пациента).
SERIES_UID = "1.3.6.1.4.1.14519.5.2.1.6279.6001.102681962408431413578140925249"
CT_RELATIVE = f"luna/subset9/{SERIES_UID}.mhd"
CT_MHD = WORKSPACE / "luna" / "subset9" / f"{SERIES_UID}.mhd"
DISPLAY_PATH = f"{SERIES_UID}.mhd"  # без абсолютного пути пользователя


def _plain(value: Any) -> Any:
    """Привести numpy-скаляры/массивы к JSON-совместимым типам."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def run_analysis_once(app: QApplication) -> dict[str, Any]:
    """Один прогон DPN-26 через AnalysisWorker по способу из test_e2e_desktop.py."""
    if not CT_MHD.is_file():
        raise FileNotFoundError(f"КТ не найдена: {CT_RELATIVE}")
    win = DesktopWindow()
    win.path_edit.setText(str(CT_MHD))
    win._validate_selected_path()

    params = dict(DEFAULT_INFERENCE)
    worker = AnalysisWorker(CT_MHD, params, "cpu", selected_mhd=win._selected_mhd, parent=win)
    progress_messages: list[str] = []
    result: dict[str, Any] = {}
    loop = QEventLoop()
    worker.progress.connect(lambda msg, pct: progress_messages.append(msg))
    worker.finished_ok.connect(
        lambda case, dets, info, meta: result.update(case=case, detections=dets, info=info, meta=meta)
    )
    worker.failed.connect(lambda msg: result.update(error=msg))
    QTimer.singleShot(600000, loop.quit)
    worker.start()
    win.show()
    loop.exec()
    win.close()
    app.processEvents()

    if "error" in result or "case" not in result:
        raise RuntimeError(f"Анализ DPN-26 не завершился: {result.get('error', 'тайм-аут')}")
    if len(progress_messages) < 3:
        raise RuntimeError("Слишком мало этапов прогресса AnalysisWorker")

    case = result["case"]
    dets: pd.DataFrame = result["detections"]
    meta = dict(case.meta)
    seg = dict(meta.get("segmentation") or {})
    seg.pop("mask_path", None)  # не сохраняем абсолютные пути
    meta["segmentation"] = seg
    cache = {
        "seriesuid": SERIES_UID,
        "ct_relative_path": CT_RELATIVE.replace("\\", "/"),
        "model": "DPN-26 (DeepLung)",
        "device": "cpu",
        "inference_params": _plain(params),
        "case": {
            "case_id": case.case_id,
            "source_format": case.source_format,
            "meta": _plain({
                k: meta[k] for k in (
                    "origin", "spacing", "extendbox", "isflip", "original_shape",
                    "direction", "segmentation", "clean_shape", "preprocess_seconds",
                ) if k in meta
            }),
        },
        "detections": _plain(dets.to_dict(orient="records")),
        "run_info": _plain({
            "timing": (result["info"].get("timing") or {}),
            "num_candidates": result["info"].get("num_candidates"),
            "inference_params": result["info"].get("inference_params"),
            "checkpoint_model_name": (result["info"].get("checkpoint") or {}).get("model_name"),
        }),
        "progress_stages": progress_messages,
    }
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DPN-26: выполнен однократно, кандидатов={len(dets)}, кэш -> {CACHE.name}")
    return cache


def load_cache() -> dict[str, Any]:
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    print(f"DPN-26: использован кэш {CACHE.name}, кандидатов={len(cache['detections'])}")
    return cache


def build_case(cache: dict[str, Any]) -> SimpleNamespace:
    meta = dict(cache["case"]["meta"])
    for key in ("origin", "spacing", "extendbox", "original_shape", "direction"):
        meta[key] = np.asarray(meta[key], dtype=np.float64)
    meta["isflip"] = bool(meta["isflip"])
    meta["seriesuid"] = cache["seriesuid"]
    meta["resolved_mhd_path"] = str(CT_MHD)  # подставляется при запуске, не из кэша
    return SimpleNamespace(
        case_id=cache["case"]["case_id"],
        source_path=str(CT_MHD),
        source_format=cache["case"]["source_format"],
        meta=meta,
    )


def choose_candidate(app: QApplication, win: DesktopWindow, dets: pd.DataFrame) -> dict[str, Any]:
    """Выбрать хорошо видимого кандидата: крупный, с высоким score и меткой вдали от краёв."""
    size = win.slice_label.contentsRect().size()
    scored: list[tuple[float, str, dict[str, Any]]] = []
    for _, row in dets.iterrows():
        cid = str(row["candidate_id"])
        win._jump_to_candidate(cid)
        app.processEvents()
        markers = [m for m in win.slice_label.markers if m.candidate_id == cid]
        if not markers:
            continue
        m = markers[0]
        edge = min(m.x, m.y, size.width() - m.x, size.height() - m.y)
        others = [o for o in win.slice_label.markers if o.candidate_id != cid]
        nearest = min((math.hypot(m.x - o.x, m.y - o.y) for o in others), default=999.0)
        if edge < 45 or nearest < 45:
            continue
        diameter = float(row.get("diameter_mm") or 0.0)
        score = float(row.get("score") or 0.0)
        if diameter < 5.0 or score < 0.9:
            continue
        rank = diameter + 2.0 * score + min(edge, 150.0) / 50.0
        scored.append((rank, cid, row.to_dict()))
    if not scored:
        raise RuntimeError("Не найден хорошо видимый кандидат с меткой на КТ")
    scored.sort(key=lambda item: item[0], reverse=True)
    best = scored[0]
    win._jump_to_candidate(best[1])
    app.processEvents()
    print(f"Выбран кандидат {best[1]}: диаметр={float(best[2]['diameter_mm']):.2f} мм, "
          f"score={float(best[2]['score']):.4f}, срез={win._slice_index}")
    return best[2]


def process_paint(app: QApplication) -> None:
    app.processEvents()
    QTimer.singleShot(120, app.quit)
    app.exec()  # дать Qt завершить отрисовку виджетов перед grab()


def grab_main_window(app: QApplication, win: DesktopWindow, cache: dict[str, Any]) -> dict[str, Any]:
    dets = pd.DataFrame(cache["detections"])
    case = build_case(cache)
    win._set_running(True)
    win._set_running(False)
    win._on_analysis_finished(
        case, dets,
        {"timing": cache["run_info"].get("timing") or {}},
        {"model_name": cache["run_info"].get("checkpoint_model_name") or "dpn26"},
    )
    process_paint(app)
    candidate = choose_candidate(app, win, dets)
    cid = str(candidate["candidate_id"])

    # Скрываем абсолютный путь пользователя в поле выбора файла.
    win.path_edit.setText(DISPLAY_PATH)
    scroll = win.findChild(QScrollArea)
    if scroll is not None:
        scroll.verticalScrollBar().setValue(0)
    process_paint(app)

    assert f"Обнаружено кандидатов: {len(dets)}" in win.lbl_summary.text()
    assert win.table.rowCount() == len(dets)
    assert win._current_candidate_id == cid
    assert any(m.candidate_id == cid for m in win.slice_label.markers)
    assert DISPLAY_PATH in win.path_edit.text() and "Users" not in win.path_edit.text()
    id_item = win.table.findItems(cid, Qt.MatchExactly)[0]
    row = id_item.row()
    diam_text = win.table.item(row, 4).text()
    assert abs(float(diam_text) - float(candidate["diameter_mm"])) < 0.02
    assert win.table.visualItemRect(id_item).intersects(win.table.viewport().rect())
    assert win.table.visualItemRect(win.table.item(row, 4)).intersects(win.table.viewport().rect())

    # Стабилизировать геометрию перед первым снимком, чтобы pixmap соответствовал размеру виджета.
    _ = win.grab()
    process_paint(app)
    win._render_view()
    process_paint(app)

    pix = win.grab()
    path = SHOTS / "01_main.png"
    if not pix.save(str(path), "PNG"):
        raise RuntimeError("Не удалось сохранить 01_main.png")
    print(f"Снимок {path.name}: {pix.width()}x{pix.height()}")
    return candidate


def compose_pair(left: QPixmap, right: QPixmap, title_left: str, title_right: str,
                 info: str) -> QPixmap:
    header_h, gap = 52, 12
    total_w = left.width() + right.width() + gap
    total_h = max(left.height(), right.height()) + header_h
    out = QPixmap(total_w, total_h)
    out.fill(QColor("#FFFFFF"))
    painter = QPainter(out)
    font_title = QFont("Segoe UI", 12)
    font_title.setBold(True)
    font_info = QFont("Segoe UI", 9)
    painter.setFont(font_title)
    painter.setPen(QColor("#16324A"))
    painter.drawText(8, 22, title_left)
    painter.drawText(left.width() + gap + 8, 22, title_right)
    painter.setFont(font_info)
    painter.setPen(QColor("#4B647A"))
    painter.drawText(8, 44, info)
    painter.drawText(left.width() + gap + 8, 44, info)
    painter.drawPixmap(0, header_h, left)
    painter.drawPixmap(left.width() + gap, header_h, right)
    painter.end()
    return out


def grab_overlay(app: QApplication, win: DesktopWindow, cid: str,
                 candidate: dict[str, Any]) -> dict[str, Any]:
    view_box = next(
        (c for c in win.findChildren(QGroupBox) if c.title() == "Просмотр срезов"),
        None,
    )
    if view_box is None:
        raise RuntimeError("Не найден QGroupBox «Просмотр срезов»")

    def state() -> dict[str, Any]:
        return {
            "plane": win._plane,
            "slice": win._slice_index,
            "width": win.spin_width.value(),
            "level": win.spin_level.value(),
            "label_size": (win.slice_label.width(), win.slice_label.height()),
            "pixmap_size": (win.slice_label.pixmap().width(), win.slice_label.pixmap().height()),
            "slider": win.slice_slider.value(),
            "max_slice": win.slice_slider.maximum(),
            "zoom": (win.slice_label.pixmap().width(), win.slice_label.pixmap().height()),
        }

    # Первый grab() завершает отложенную перекомпоновку; перерисовываем срез в установившемся размере.
    _ = view_box.grab()
    process_paint(app)
    win._render_view()
    process_paint(app)

    before = state()
    assert cid in [m.candidate_id for m in win.slice_label.markers]
    frame_on = view_box.grab()

    # Переключаем ТОЛЬКО видимость меток: никаких изменений среза, масштаба, окна или уровня.
    win.btn_toggle_markers.setChecked(False)
    process_paint(app)
    after = state()
    assert before == after, f"Состояние просмотра изменилось: {before} != {after}"
    assert not win._show_markers and not win.slice_label.markers
    frame_off = view_box.grab()
    assert frame_on.size() == frame_off.size()

    # Пиксельная сверка: неизменные элементы управления должны совпадать, а область КТ — отличаться.
    img_on, img_off = frame_on.toImage(), frame_off.toImage()
    def diff_count(widget: Any) -> int:
        rect = widget.rect().translated(view_box.mapFromGlobal(widget.mapToGlobal(widget.rect().topLeft())))
        diff = 0
        for y in range(rect.top(), rect.bottom()):
            for x in range(rect.left(), rect.right()):
                if img_on.pixelColor(x, y) != img_off.pixelColor(x, y):
                    diff += 1
        return diff

    for widget in (win.lbl_slice, win.combo_plane, win.spin_width, win.spin_level, win.slice_slider):
        assert diff_count(widget) == 0, f"Пиксели виджета {widget.objectName() or widget.__class__.__name__} изменились"
    assert diff_count(win.slice_label) > 100, "Метки на КТ не изменились между кадрами"

    info = (f"{PLANE_LABELS[win._plane]} | Срез {win._slice_index} из "
            f"{win.slice_slider.maximum()} | Окно {win.spin_width.value()} HU | "
            f"Уровень {win.spin_level.value()} HU | {DISPLAY_PATH}")
    pair = compose_pair(frame_on, frame_off, "Метки включены", "Метки скрыты", info)
    path = SHOTS / "02_overlay.png"
    if not pair.save(str(path), "PNG"):
        raise RuntimeError("Не удалось сохранить 02_overlay.png")
    print(f"Снимок {path.name}: {pair.width()}x{pair.height()}, состояние кадров совпадает: {before}")
    return {"before": before, "after": after, "candidate_id": cid,
            "diameter_mm": float(candidate["diameter_mm"]), "score": float(candidate["score"])}


def write_captions(cache: dict[str, Any], candidate: dict[str, Any], overlay: dict[str, Any]) -> None:
    cid = str(candidate["candidate_id"])
    world = np.array([float(candidate["coordZ"]), float(candidate["coordY"]), float(candidate["coordX"])])
    orig_voxel = world_to_original_voxel(world, build_case(cache).meta)[0]
    slice_no = overlay["before"]["slice"]
    plane_forms = {
        "axial": ("аксиальная", "аксиальном", "аксиального"),
        "coronal": ("корональная", "корональном", "коронального"),
        "sagittal": ("сагиттальная", "сагиттальном", "сагиттального"),
    }
    plane_nom, plane_loc, plane_gen = plane_forms[overlay["before"]["plane"]]
    text = f"""# Подписи к рисункам главы 4

Исследование: обезличенная КТ LUNA16, серия (Series Instance UID): `{SERIES_UID}`.
Файл данных: `{cache['ct_relative_path']}` (без абсолютных путей пользователя).
Детектор: {cache['model']} (конфиг `luna16_dpn26.json`, веса `last.pt`), параметры по умолчанию из `app/core/config.py`, устройство `cpu`.
Результат анализа сохранён в `dpn26_analysis_cache.json` и переиспользован при создании снимков; инференс выполнялся один раз, число кандидатов: {len(cache['detections'])}.

Выбранный кандидат: `{cid}` (диаметр модели {float(candidate['diameter_mm']):.2f} мм, score {float(candidate['score']):.4f}; score модели не является вероятностью рака).
Плоскость: {plane_nom} (`{overlay['before']['plane']}`), номер среза: {slice_no} из {overlay['before']['max_slice']}.
Окно: {overlay['before']['width']} HU, уровень: {overlay['before']['level']} HU.
Воксельные координаты кандидата в исходном объёме КТ (z, y, x): ({orig_voxel[0]:.1f}, {orig_voxel[1]:.1f}, {orig_voxel[2]:.1f}).

## Рисунки

**Рис. 1 (`01_main.png`)** — главное окно приложения после анализа DPN-26: сводка «Обнаружено кандидатов: {len(cache['detections'])}», выбранная строка `{cid}` в таблице кандидатов с диаметром модели {float(candidate['diameter_mm']):.2f} мм, карточка узелка и соответствующая метка `{cid}` на {plane_loc} срезе {slice_no} КТ. Абсолютный путь к файлу скрыт, указано имя обезличенной серии.

**Рис. 2 (`02_overlay.png`)** — два снимка одного и того же {plane_gen} среза {slice_no} рядом: слева «Метки включены» (видна метка `{cid}`), справа «Метки скрыты». Между кадрами переключалась только видимость меток (`btn_toggle_markers`); номер среза ({slice_no}), масштаб ({overlay['before']['zoom'][0]}×{overlay['before']['zoom'][1]} пикселей), окно ({overlay['before']['width']} HU) и уровень ({overlay['before']['level']} HU) не изменялись и совпадают в обоих кадрах.
"""
    (SHOTS / "captions.md").write_text(text, encoding="utf-8")
    (CHAPTER4 / "captions.md").write_text(text, encoding="utf-8")


def main() -> int:
    SHOTS.mkdir(parents=True, exist_ok=True)
    cache = load_cache() if CACHE.is_file() else run_analysis_once(QApplication([]))
    app = QApplication.instance() or QApplication([])

    win = DesktopWindow()
    win.resize(1680, 990)
    win.show()
    process_paint(app)
    candidate = grab_main_window(app, win, cache)
    cid = str(candidate["candidate_id"])
    overlay = grab_overlay(app, win, cid, candidate)
    write_captions(cache, candidate, overlay)
    win.close()
    print("Готово: 01_main.png, 02_overlay.png, captions.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
