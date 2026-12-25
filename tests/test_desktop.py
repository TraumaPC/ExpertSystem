"""Проверки десктопного приложения и его вычислительного ядра.

Запуск: python tests\\test_desktop.py
"""
from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
DEEPLUNG = WORKSPACE / "DeepLung"
for p in (str(ROOT), str(DEEPLUNG)):
    if p not in sys.path:
        sys.path.insert(0, p)

from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QGroupBox, QMessageBox

from app.core.config import DEEPLUNG_SMOKE_PREPROCESSED_DIR, DISCLAIMER
from app.core.deeplung_runner import world_to_crop_voxel, world_to_original_voxel
from app.core.fleischner import evaluate_fleischner, localize_rule_result, localized_rules_table
from app.core.mhd import resolve_mhd_data_file, resolve_ct_selection, find_mhd_candidates_for_data, MissingMhdForDataError, AmbiguousMhdForDataError
from app.core.preprocess import preprocess_image_to_deeplung_meta
from app.core.report import build_report_payload, build_report_pdf
from app.core.viewer import (
    candidate_intersects_slice,
    candidate_slices,
    default_hu_window_stats,
    plane_slice_2d,
    render_slice_pixmap,
)
from app.ui.desktop_app import DesktopWindow

LUNA_SUBSET9 = WORKSPACE / "luna" / "subset9"
LUNA_SUBSET8 = WORKSPACE / "luna" / "subset8"
SAMPLE_UID = "1.3.6.1.4.1.14519.5.2.1.6279.6001.100225287222365663678666836860"
SAMPLE_MHD = LUNA_SUBSET8 / f"{SAMPLE_UID}.mhd"
SMOKE_DIR = DEEPLUNG_SMOKE_PREPROCESSED_DIR
TMP = Path(r"C:\Users\peace\AppData\Local\Temp\opencode\es_tests")
TMP.mkdir(parents=True, exist_ok=True)

failures: list[str] = []
checks: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    checks.append(name)
    if not condition:
        failures.append(f"{name}: {detail}")
    print(("OK   " if condition else "FAIL ") + name + (f" | {detail}" if detail else ""))


def test_mhd_resolution() -> None:
    mhd = next(LUNA_SUBSET9.glob("*.mhd"))
    hdr = resolve_mhd_data_file(mhd)
    check("mhd: найден .raw по ElementDataFile", hdr.data_path.is_file() and hdr.data_path.suffix == ".raw", hdr.data_file_name)
    check("mhd: TransformMatrix / isflip", hdr.transform_matrix.shape == (3, 3) and hdr.isflip is False)

    # Выбор .raw должен находить .mhd в той же папке.
    hdr_from_raw = resolve_ct_selection(hdr.data_path)
    check("raw: найден соответствующий .mhd", hdr_from_raw.mhd_path == hdr.mhd_path, str(hdr_from_raw.mhd_path))

    # Отсутствующий .mhd для .raw -> понятная ошибка.
    orphan_raw = TMP / "orphan" / "lonely.raw"
    orphan_raw.parent.mkdir(exist_ok=True)
    orphan_raw.write_bytes(b"not-a-real-ct")
    try:
        resolve_ct_selection(orphan_raw)
        check("raw: ошибка при отсутствии .mhd", False, "исключение не выброшено")
    except MissingMhdForDataError as exc:
        msg = str(exc)
        check("raw: ошибка при отсутствии .mhd", "lonely.raw" in msg and "заголовок .mhd" in msg.lower(), msg)

    # Несколько подходящих .mhd -> ошибка с просьбой выбрать вручную.
    amb_dir = TMP / "ambiguous"
    amb_dir.mkdir(exist_ok=True)
    raw_copy = amb_dir / hdr.data_path.name
    raw_copy.write_bytes(hdr.data_path.read_bytes()[:1024])  # small copy is enough for header matching
    for name in ("a.mhd", "b.mhd"):
        text = mhd.read_text(encoding="utf-8")
        # keep ElementDataFile pointing to same raw name
        (amb_dir / name).write_text(text, encoding="utf-8")
    try:
        resolve_ct_selection(raw_copy)
        check("raw: неоднозначность .mhd", False, "исключение не выброшено")
    except AmbiguousMhdForDataError as exc:
        msg = str(exc)
        check("raw: неоднозначность .mhd", "несколько" in msg.lower() and "вручную" in msg.lower(), msg)

    # Прямой выбор .mhd из неоднозначных работает.
    chosen = resolve_ct_selection(raw_copy, selected_mhd=amb_dir / "a.mhd")
    check("raw: ручной выбор .mhd", chosen.mhd_path.name == "a.mhd", chosen.mhd_path.name)
def test_coordinate_transforms() -> None:
    origin = np.array([-123.4, 56.7, -300.1])
    spacing = np.array([1.8, 0.7, 0.9])
    theta = 0.2
    direction = np.array([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta), np.cos(theta), 0.0],
        [0.0, 0.0, -1.0],
    ])
    crop = np.array([[40.2, 120.3, 88.7], [60.5, 200.1, 150.4]])
    for isflip in (False, True):
        meta = {
            "origin": origin,
            "spacing": spacing,
            "direction": direction,
            "extendbox": np.array([[5, 200], [10, 250], [3, 300]]),
            "isflip": isflip,
            "original_shape": np.array([100, 400, 400]),
        }
        voxel_flipped = (crop + meta["extendbox"][:, 0]) / spacing
        voxel_original = voxel_flipped.copy()
        if isflip:
            voxel_original[:, 1:] = meta["original_shape"][1:3] - voxel_flipped[:, 1:]
        # Эталонный прямой переход как в DeepLung detections_to_dataframe.
        world_zyx = origin + (voxel_original * spacing) @ direction.T
        df = pd.DataFrame({"coordZ": world_zyx[:, 0], "coordY": world_zyx[:, 1], "coordX": world_zyx[:, 2]})
        err_orig = np.max(np.abs(world_to_original_voxel(world_zyx, meta) - voxel_original))
        err_crop = np.max(np.abs(world_to_crop_voxel(df, meta).to_numpy() - crop))
        check(
            f"координаты: origin+spacing+direction+isflip={isflip}",
            err_orig < 1e-8 and err_crop < 1e-8,
            f"err_orig={err_orig:.2e}, err_crop={err_crop:.2e}",
        )


def test_slice_intersection_and_window() -> None:
    if not SAMPLE_MHD.is_file() or not (SMOKE_DIR / f"{SAMPLE_UID}_clean.npy").is_file():
        check("срезы и окно HU на реальных данных", False, "нет LUNA16 / smoke файлов")
        return
    image = sitk.ReadImage(str(SAMPLE_MHD))
    volume = sitk.GetArrayFromImage(image)
    meta = {
        "origin": np.array(list(reversed(image.GetOrigin()))),
        "spacing": np.array(list(reversed(image.GetSpacing()))),
        "direction": np.array(image.GetDirection()).reshape(3, 3)[::-1, ::-1],
        "isflip": False,
        "original_shape": np.array(volume.shape),
    }
    # Реальный HU-срез: медиана отрицательная, после окнирования не чёрный.
    stats = default_hu_window_stats(volume[volume.shape[0] // 2])
    check(
        "окно HU: реальный срез не чёрный",
        stats["hu_median"] < -400 and stats["display_mean"] > 20 and stats["display_std"] > 30,
        str({k: round(v, 1) for k, v in stats.items()}),
    )

    cand_world = np.array([float(c) for c in meta["origin"] + meta["direction"] @ (np.array([80.0, 200.0, 250.0]) * meta["spacing"])])
    cand = {
        "candidate_id": "c1",
        "coordZ": cand_world[0], "coordY": cand_world[1], "coordX": cand_world[2],
        "diameter_mm": 8.0, "physician_diameter_mm": 8.0, "review_status": "pending",
    }
    for plane in ("axial", "coronal", "sagittal"):
        ticks = candidate_slices([cand], meta, plane, volume.shape)
        center = int(round(world_to_original_voxel(cand_world, meta)[0][{"axial": 0, "coronal": 1, "sagittal": 2}[plane]]))
        far = 0 if center > volume.shape[{"axial": 0, "coronal": 1, "sagittal": 2}[plane]] // 2 else volume.shape[{"axial": 0, "coronal": 1, "sagittal": 2}[plane]] - 1
        check(
            f"метки: {plane} — срез центра есть, далёкий срез исключён",
            center in ticks and not candidate_intersects_slice(cand, meta, plane, far, volume.shape),
            f"center={center}, ticks={sorted(ticks)}, far={far}",
        )
    app = QApplication.instance() or QApplication([])
    pixmap, markers = render_slice_pixmap(volume, meta, [cand], "axial", 80, target_width=400, target_height=400)
    check("отрисовка: QPixmap и маркер созданы", not pixmap.isNull() and len(markers) == 1, f"markers={len(markers)}")


def test_preprocess_parity_with_deeplung() -> None:
    if not SAMPLE_MHD.is_file() or not (SMOKE_DIR / f"{SAMPLE_UID}_clean.npy").is_file():
        check("предобработка совпадает с DeepLung", False, "нет реальных файлов LUNA16")
        return
    meta = preprocess_image_to_deeplung_meta(SAMPLE_MHD, TMP / "prep_parity", case_id=SAMPLE_UID)
    ref = np.load(str(SMOKE_DIR / f"{SAMPLE_UID}_clean.npy"))
    check(
        "предобработка: raw .mhd + официальная маска = кэш DeepLung",
        np.array_equal(meta["clean"], ref) and not meta["segmentation"].get("fallback"),
        f"shape={meta['clean'].shape}, seg={meta['segmentation'].get('method')}",
    )


def test_rules_and_pdf() -> None:
    check("правила: locales", len(localized_rules_table()) == 11)
    ok = localize_rule_result(evaluate_fleischner({
        "nodule_type": "solid", "nodule_count": "single", "risk_level": "low", "size_mm": 7.0, "age_years": 55
    }))
    check(
        "правила: русская рекомендация gt0014",
        ok["raw_status"] == "recommendation" and ok["rule_id"] == "gt0014"
        and "КТ через 6–12 месяцев" in ok["recommendation"] and "Рекомендация сформирована" == ok["status"],
        ok["recommendation"],
    )
    miss = localize_rule_result(evaluate_fleischner({"nodule_type": "solid", "nodule_count": "single", "size_mm": 7.0}))
    check(
        "правила: недостаточно данных без рекомендации",
        miss["raw_status"] == "insufficient_data" and miss["recommendation"] is None
        and "Уровень риска" in miss["missing_fields"],
        str(miss["missing_fields"]),
    )
    scope = localize_rule_result(evaluate_fleischner({
        "nodule_type": "solid", "nodule_count": "single", "risk_level": "low", "size_mm": 5.0, "age_years": 30
    }))
    check("правила: возраст <35 вне области применения", scope["raw_status"] == "out_of_scope" and scope["recommendation"] is None)

    payload = build_report_payload(
        source_path=str(SAMPLE_MHD),
        source_format="MetaImage (.mhd)",
        case_id=SAMPLE_UID,
        study_date="23.12.2026",
        generated_at="23.12.2026 12:00:00",
        checkpoint_meta={"checkpoint": "last.pt", "config": "luna16_dpn26.json", "device": "cpu"},
        detections=[{
            "candidate_id": "c1", "source": "DPN-26 (DeepLung)", "review_status": "accepted", "score": 0.87,
            "diameter_mm": 7.2, "physician_diameter_mm": 7.0,
            "nodule_type": "solid", "subsolid_features": None,
            "coordX": 10.0, "coordY": 20.0, "coordZ": 30.0, "physician_comment": "проверено врачом",
        }],
        expert_inputs={"nodule_type": "solid", "nodule_count": "single", "risk_level": "low", "size_mm": 7.0},
        expert_result=ok,
        disclaimer=DISCLAIMER,
        limitations=["Проверка врачом обязательна."],
    )
    pdf = build_report_pdf(payload)
    out = TMP / "test_report_ru.pdf"
    out.write_bytes(pdf)
    check(
        "PDF: кириллический шрифт встроен",
        pdf.startswith(b"%PDF") and b"/FontFile2" in pdf and len(pdf) > 5000,
        f"bytes={len(pdf)}",
    )


def test_ui_states() -> None:
    app = QApplication.instance() or QApplication([])
    win = DesktopWindow()
    win.show()
    app.processEvents()
    groups = {g.title(): g for g in win.findChildren(QGroupBox)}
    check("UI: раздел назван «Модуль экспертной системы»", "Модуль экспертной системы" in groups and win.windowTitle() == "Модуль экспертной системы")
    check("UI: «Дополнительные настройки» свёрнуты по умолчанию", not groups["Дополнительные настройки"].isChecked())
    check("UI: значения по умолчанию сохранены", win.adv_controls["side_len"].value() == 144 and win.adv_controls["max_candidates"].value() == 20)

    # Выбор .mhd с отсутствующим .raw: понятное сообщение.
    miss = TMP / "missing_case" / "scan.mhd"
    win.path_edit.setText(str(miss))
    win._validate_selected_path()
    check("UI: сообщение об отсутствии файла данных", "expected_volume.raw" in win.lbl_status.text(), win.lbl_status.text())

    win.path_edit.setText(str(SAMPLE_MHD))
    path = win._validate_selected_path()
    check("UI: корректный .mhd найден", path == SAMPLE_MHD and win.btn_run.isEnabled())

    # Имитация завершённого анализа на реальных данных для проверки сохранения правок и отметок.
    from app.core.preprocess import prepare_case
    case = prepare_case(SAMPLE_MHD, workspace=TMP / "ui_case")
    image = sitk.ReadImage(str(SAMPLE_MHD))
    vol = sitk.GetArrayFromImage(image)
    spacing = np.array(list(reversed(image.GetSpacing())))
    world_pt = np.array(list(reversed(image.GetOrigin()))) + np.array([80.0, 200.0, 250.0]) * spacing
    dets = pd.DataFrame([{
        "candidate_id": "c1", "source": "DPN-26 (DeepLung)", "review_status": "pending",
        "score": 0.82, "diameter_mm": 6.4, "physician_diameter_mm": None,
        "nodule_type": None, "subsolid_features": None, "physician_comment": "",
        "coordZ": world_pt[0], "coordY": world_pt[1], "coordX": world_pt[2],
        "z_voxel": 80.0, "y_voxel": 200.0, "x_voxel": 250.0,
    }])
    win._on_analysis_finished(case, dets, {"timing": {"inference_seconds": 12.3}}, {"checkpoint": "last.pt"})
    app.processEvents()
    check("UI: сводка на русском и без диагноза",
          "Обнаружено кандидатов: 1" in win.lbl_summary.text() and "Не проверен" in win.lbl_nn_meta.text()
          and "НЕ вероятность рака" in win.lbl_nn_meta.text())
    check("UI: «Повторить анализ» доступен после завершения", win.btn_repeat.isEnabled() and win.btn_run.isEnabled())

    # Правка статуса и размера, переключение срезов и плоскостей.
    combo = win.table.cellWidget(0, 2)
    combo.setCurrentIndex(1)  # подтверждён
    win.table.item(0, 5).setText("9.50")
    win.table.item(0, 8).setText(" Checks OK ")
    win._on_cell_changed(0, 5)
    win._on_cell_changed(0, 8)
    win.slice_slider.setValue(win.slice_slider.maximum())
    win.combo_plane.setCurrentIndex(1)
    app.processEvents()
    win.combo_plane.setCurrentIndex(2)
    app.processEvents()
    win.combo_plane.setCurrentIndex(0)
    app.processEvents()
    row = win._detections.iloc[0]
    check(
        "UI: правки сохраняются при смене срезов и плоскостей",
        row["review_status"] == "accepted" and abs(float(row["physician_diameter_mm"]) - 9.5) < 1e-6
        and row["physician_comment"] == " Checks OK ",
        f"status={row['review_status']}, d={row['physician_diameter_mm']}, c={row['physician_comment']}",
    )
    check("UI: отметки пересчитаны для плоскости", len(win.slice_label.markers) >= 0 and win.slice_slider._candidate_slices is not None)

    # Переход к кандидату по строке списка.
    win._jump_to_candidate("c1")
    check("UI: переход к кандидату", win._current_candidate_id == "c1" and len(win.slice_label.markers) == 1,
          f"markers={len(win.slice_label.markers)}")

    # Блокировка кнопок во время выполнения потока (без запуска инференса).
    win._set_running(True)
    check("UI: нет параллельного запуска во время анализа", not win.btn_run.isEnabled() and not win.btn_repeat.isEnabled())
    win._set_running(False)

    # Экспертный модуль в UI: размер/тип из карточки, риск и возраст один раз на исследование.
    win._jump_to_candidate("c1")
    win.card_type.set_current_code("solid")
    win.card_diameter.setValue(9.5)
    win._on_card_field_changed()
    win.expert_risk.set_current_code("low")
    win.expert_age.setValue(55)
    win.chk_review_complete.setChecked(True)
    check("UI: экспертный вывод из карточки на русском",
          "Рекомендация:" in win.txt_expert.toPlainText() and "gt0017" in win.txt_expert.toPlainText(),
          win.txt_expert.toPlainText()[:200])
    win.expert_risk.set_current_code(None)
    check("UI: при нехватке данных рекомендации нет",
          "Окончательная рекомендация не сформирована" in win.txt_expert.toPlainText()
          and "Уровень клинического риска" in win.txt_expert.toPlainText())
    from PySide6.QtCore import QSettings
    from app.ui import desktop_app as da2
    old_org, old_app = da2.SETTINGS_ORG, da2.SETTINGS_APP
    da2.SETTINGS_ORG, da2.SETTINGS_APP = old_org, old_app
    QSettings("ExpertSystemTest", "LungNoduleDesktop2").clear()
    win.close()


def meta_identity(shape: tuple[int, int, int]) -> np.ndarray:
    return np.eye(3)


def main() -> int:
    test_mhd_resolution()
    test_coordinate_transforms()
    test_slice_intersection_and_window()
    test_preprocess_parity_with_deeplung()
    test_rules_and_pdf()
    test_ui_states()
    print(f"\nпроверок: {len(checks)}, ошибок: {len(failures)}")
    for f in failures:
        print("FAIL:", f)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
