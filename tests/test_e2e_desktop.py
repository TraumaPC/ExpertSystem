"""Сквозная проверка: .mhd -> AnalysisWorker -> UI -> сверка с DeepLung -> PDF.

Запуск: python tests\\test_e2e_desktop.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
DEEPLUNG = WORKSPACE / "DeepLung"
for p in (str(ROOT), str(DEEPLUNG)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.core.analysis_worker import AnalysisWorker
from app.core.config import DEFAULT_INFERENCE, DISCLAIMER
from app.core.deeplung_runner import load_deeplung, world_to_original_voxel
from app.core.report import build_report_payload, build_report_pdf
from app.core.viewer import candidate_slices, default_hu_window_stats, plane_slice_2d, render_slice_pixmap
from app.ui.desktop_app import DesktopWindow
from deeplung.inference import load_volume_metadata, predict_volume

SAMPLE_UID = "1.3.6.1.4.1.14519.5.2.1.6279.6001.100225287222365663678666836860"
SAMPLE_MHD = WORKSPACE / "luna" / "subset8" / f"{SAMPLE_UID}.mhd"
CACHE = DEEPLUNG / "data" / "preprocessed_smoke"
TMP = Path(r"C:\Users\peace\AppData\Local\Temp\opencode\es_e2e")
TMP.mkdir(parents=True, exist_ok=True)

failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(("OK   " if condition else "FAIL ") + name + (f" | {detail}" if detail else ""))
    if not condition:
        failures.append(name)


def main() -> int:
    if not SAMPLE_MHD.is_file() or not (CACHE / f"{SAMPLE_UID}_clean.npy").is_file():
        print("Нет реальных файлов LUNA16 / DeepLung smoke: сквозная проверка пропущена.")
        return 2

    app = QApplication([])
    win = DesktopWindow()
    win.path_edit.setText(str(SAMPLE_MHD))
    win._validate_selected_path()

    params = dict(DEFAULT_INFERENCE)
    worker = AnalysisWorker(SAMPLE_MHD, params, "cpu")
    progress_messages: list[str] = []
    result: dict = {}
    loop = QEventLoop()
    worker.progress.connect(lambda msg, pct: progress_messages.append(msg))
    worker.finished_ok.connect(lambda case, dets, info, meta: (result.update(case=case, detections=dets, info=info, meta=meta), loop.quit()))
    worker.failed.connect(lambda msg: (result.update(error=msg), loop.quit()))
    QTimer.singleShot(600000, loop.quit)
    worker.start()
    win.show()
    # Пока поток работает, главный цикл продолжает обрабатывать события UI.
    loop.exec()
    win._worker = worker if worker.isRunning() else None

    if "error" in result:
        check("сквозной анализ через AnalysisWorker", False, result["error"])
        return 1
    if "case" not in result:
        check("сквозной анализ через AnalysisWorker", False, "тайм-аут")
        return 1

    dets = result["detections"]
    check("сквозной анализ через AnalysisWorker", len(dets) > 0 and len(progress_messages) >= 3,
          f"кандидатов={len(dets)}, этапов={len(progress_messages)}")

    # Прямой инференс DeepLung с теми же параметрами на эталонном кэше.
    meta = load_volume_metadata(str(CACHE), SAMPLE_UID)
    artifacts = load_deeplung(device="cpu")
    direct, _ = predict_volume(
        artifacts.net, artifacts.get_pbb, artifacts.model_config, meta, artifacts.device,
        side_len=int(params["side_len"]), margin=int(params["margin"]), batch_size=int(params["batch_size"]),
        amp=False, det_thresh=float(params["det_thresh"]), nms_threshold=float(params["nms_threshold"]),
        min_diameter=float(params["min_diameter"]), max_candidates=int(params["max_candidates"]),
    )
    cols = ["coordX", "coordY", "coordZ", "probability", "diameter_mm"]
    a = dets[cols].round(6).reset_index(drop=True)
    b = direct[cols].round(6).reset_index(drop=True)
    check("совпадение с эталонным DeepLung (raw .mhd + маска == кэш)", a.equals(b),
          f"adapter={len(a)}, direct={len(b)}")

    # Передаём результат в окно и проверяем отображение на нескольких срезах.
    win._set_running(True)
    win._set_running(False)
    win._on_analysis_finished(result["case"], dets, result["info"], result["meta"])
    app.processEvents()
    check("UI: сводка и таблица кандидатов",
          f"Обнаружено кандидатов: {len(dets)}" in win.lbl_summary.text() and win.table.rowCount() == len(dets))
    check("UI: отметки на шкале ползунка", len(win.slice_slider._candidate_slices) > 0,
          f"срезов={len(win.slice_slider._candidate_slices)}")

    image = sitk.ReadImage(str(SAMPLE_MHD))
    vol = sitk.GetArrayFromImage(image)
    stats = default_hu_window_stats(vol[vol.shape[0] // 2])
    check("UI: исходные срезы видны в лёгочном окне", stats["display_mean"] > 30 and stats["display_std"] > 30,
          f"mean={stats['display_mean']:.1f}, std={stats['display_std']:.1f}")
    marked_slices = sorted(win.slice_slider._candidate_slices)[:5]
    for idx in marked_slices:
        win.slice_slider.setValue(idx)
        app.processEvents()
        if not win.slice_label.markers:
            check(f"UI: метка на срезе {idx}", False, "нет маркеров")
            break
    else:
        check("UI: метки на нескольких срезах", True, f"проверено {len(marked_slices)} срезов")

    # Проверка не-crossing среза: далёкий от всех кандидатов срез не содержит меток.
    cand_meta = result["case"].meta
    all_ticks = candidate_slices(dets.to_dict(orient="records"), cand_meta, "axial", vol.shape)
    far = next((i for i in range(vol.shape[0]) if i not in all_ticks), None)
    if far is not None:
        win.slice_slider.setValue(far)
        app.processEvents()
        check("UI: нет метки на срезе вне области кандидатов", len(win.slice_label.markers) == 0, f"срез={far}")
    else:
        check("UI: нет метки на срезе вне области кандидатов", True, "нет свободных срезов")

    # Проверка координат отображения на реальном кандидате.
    first = dets.iloc[0]
    world = np.array([float(first["coordZ"]), float(first["coordY"]), float(first["coordX"])])
    original_voxel = world_to_original_voxel(world, cand_meta)[0]
    check("координаты: реальный кандидат внутри объёма КТ",
          all(0 <= original_voxel[i] < vol.shape[i] for i in range(3)),
          f"воксель zyx={np.round(original_voxel, 1).tolist()}, форма={vol.shape}")

    # Подтверждение, исправление размера в карточке, экспертный вывод, PDF.
    win.table.cellWidget(0, 2).setCurrentIndex(1)
    cid = str(dets.iloc[0]["candidate_id"])
    win._jump_to_candidate(cid)
    win.card_diameter.setValue(8.2)
    win.card_type.set_current_code("solid")
    win._on_card_field_changed()
    win.expert_risk.set_current_code("high")
    win.expert_age.setValue(62)
    win.chk_review_complete.setChecked(True)
    check("UI: экспертный вывод сработал из подтверждённой карточки",
          "Рекомендация:" in win.txt_expert.toPlainText(),
          win.txt_expert.toPlainText()[:180])

    payload = build_report_payload(
        source_path=result["case"].source_path,
        source_format=result["case"].source_format,
        case_id=result["case"].case_id,
        study_date="23.12.2026",
        generated_at="23.12.2026 12:00:00",
        checkpoint_meta=result["meta"],
        detections=win._candidate_records(),
        expert_inputs=win._expert_inputs(),
        expert_result=win._expert_result,
        disclaimer=DISCLAIMER,
        limitations=["Проверка врачом обязательна."],
        result_signature=win._expert_signature,
    )
    pdf = build_report_pdf(payload)
    (TMP / "e2e_report.pdf").write_bytes(pdf)
    check("PDF: отчёт с кириллицей на реальных данных", pdf.startswith(b"%PDF") and b"/FontFile2" in pdf,
          f"bytes={len(pdf)}")
    win.close()
    print("\nошибок:", len(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
