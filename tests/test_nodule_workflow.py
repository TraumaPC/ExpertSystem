"""Сквозная проверка единого процесса: DPN-26 -> карточки врача -> Fleischner -> PDF.

Запуск: python tests\\test_nodule_workflow.py
"""
from __future__ import annotations

import base64
import os
import re
import sys
import zlib
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import SimpleITK as sitk
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import DISCLAIMER
from app.core.deeplung_runner import world_to_original_voxel
from app.core.fleischner import localize_rule_result, evaluate_study
from app.core.preprocess import prepare_case
from app.core.report import build_report_payload, build_report_pdf
from app.ui.desktop_app import DesktopWindow, SOURCE_PHYSICIAN

SAMPLE_UID = "1.3.6.1.4.1.14519.5.2.1.6279.6001.100225287222365663678666836860"
SAMPLE_MHD = WORKSPACE / "luna" / "subset8" / f"{SAMPLE_UID}.mhd"
TMP = Path(r"C:\Users\peace\AppData\Local\Temp\opencode\es_workflow")
TMP.mkdir(parents=True, exist_ok=True)

failures: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("OK   " if cond else "FAIL ") + name + (f" | {detail}" if detail else ""))
    if not cond:
        failures.append(name)


def _pdf_stream(pdf: bytes, obj_num: int) -> bytes:
    m = re.search(rb"\n" + str(obj_num).encode() + rb" 0 obj\s*<<(.*?)>>\s*stream\r?\n", pdf, re.S)
    if m is None:
        return b""
    dic = m.group(1)
    length_m = re.search(rb"/Length\s+(\d+)", dic)
    if length_m is None:
        return b""
    raw = pdf[m.end():m.end() + int(length_m.group(1))]
    if b"/ASCII85Decode" in dic:
        try:
            raw = base64.a85decode(raw, adobe=True)
        except Exception:
            return b""
    if b"/FlateDecode" in dic:
        try:
            raw = zlib.decompress(raw)
        except zlib.error:
            return b""
    return raw


def _pdf_string_bytes(raw: bytes) -> bytes:
    out = bytearray()
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch == 92 and i + 1 < len(raw):
            nxt = raw[i + 1]
            if 48 <= nxt <= 55:
                j, digits = i + 1, b""
                while j < len(raw) and len(digits) < 3 and 48 <= raw[j] <= 55:
                    digits += bytes([raw[j]])
                    j += 1
                out.append(int(digits, 8))
                i = j
                continue
            out.append({110: 10, 114: 13, 116: 9, 40: 40, 41: 41, 92: 92}.get(nxt, nxt))
            i += 2
            continue
        out.append(ch)
        i += 1
    return bytes(out)


def pdf_text(pdf: bytes) -> str:
    """Декодировать текст PDF (встроенный кириллический TTF + ToUnicode CMap)."""
    objs = {
        int(m.group(1)): m.group(2)
        for m in re.finditer(rb"(\d+) 0 obj\s*<<(.*?)>>\s*endobj", pdf, re.S)
    }
    cmaps: dict[str, dict[int, str]] = {}
    for _num, dic in objs.items():
        to_uni = re.search(rb"/ToUnicode\s+(\d+) 0 R", dic)
        name = re.search(rb"/Name\s*(/[^\s/]+)", dic)
        if to_uni is None or name is None:
            continue
        cmap_stream = _pdf_stream(pdf, int(to_uni.group(1)))
        cmap: dict[int, str] = {}
        for block in re.findall(rb"beginbfchar(.*?)endbfchar", cmap_stream, re.S):
            for src, dst in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block):
                cmap[int(src, 16)] = bytes.fromhex(dst.decode()).decode("utf-16-be", errors="ignore")
        cmaps[name.group(1).decode("latin-1")] = cmap
    chunks: list[str] = []
    for m in re.finditer(rb"/Contents\s+(\d+) 0 R", pdf):
        text = _pdf_stream(pdf, int(m.group(1))).decode("latin-1")
        font = "F1"
        for tok in re.finditer(r"/(F\d+\+0|F1)\s+[\d.]+\s+Tf|\(((?:\\.|[^\\)])*)\)\s*Tj", text, re.S):
            if tok.group(1):
                font = tok.group(1)
            else:
                raw = _pdf_string_bytes(tok.group(2).encode("latin-1"))
                cmap = cmaps.get("/" + font, {})
                chunks.append("".join(cmap.get(code, chr(code)) for code in raw))
    return "\n".join(chunks)


def payload_for(win: DesktopWindow) -> dict:
    win._evaluate_expert()
    case = win._case
    return build_report_payload(
        source_path=case.source_path,
        source_format=case.source_format,
        case_id=case.case_id,
        study_date="24.12.2026",
        generated_at="24.12.2026 12:00:00",
        checkpoint_meta=win._artifacts_meta,
        detections=win._candidate_records(),
        expert_inputs=win._expert_inputs(),
        expert_result=win._expert_result,
        disclaimer=DISCLAIMER,
        limitations=["Проверка врачом обязательна."],
        result_signature=win._expert_signature,
    )


def set_card(win: DesktopWindow, cid: str, *, status: str | None = None,
             diameter: float | None = None, nodule_type: str | None = None,
             subsolid: str | None = None) -> None:
    win._jump_to_candidate(cid)
    win._updating_card = True
    if status is not None:
        win.card_status.set_current_code(status)
    if diameter is not None:
        win.card_diameter.setValue(diameter)
    if nodule_type is not None:
        win.card_type.set_current_code(nodule_type)
    if subsolid == "clear":
        win.card_subsolid.set_current_code(None)
    elif subsolid is not None:
        win.card_subsolid.set_current_code(subsolid)
    win._updating_card = False
    win._on_card_field_changed()


def make_candidate(cid: str, origin: np.ndarray, spacing: np.ndarray,
                   world_offset: tuple[float, float, float], diameter: float, score: float) -> dict:
    world = origin + np.array(world_offset) * spacing
    return {
        "candidate_id": cid, "review_status": "pending", "score": score,
        "diameter_mm": diameter, "physician_diameter_mm": None,
        "coordZ": world[0], "coordY": world[1], "coordX": world[2],
    }


def main() -> int:
    if not SAMPLE_MHD.is_file():
        print("Нет реального LUNA16 .mhd: проверка пропущена.")
        return 2

    app = QApplication.instance() or QApplication([])
    win = DesktopWindow()
    win.show()
    app.processEvents()

    case = prepare_case(SAMPLE_MHD, workspace=TMP / "case")
    image = sitk.ReadImage(str(SAMPLE_MHD))
    vol = sitk.GetArrayFromImage(image)
    origin = np.array(list(reversed(image.GetOrigin())), dtype=np.float64)
    spacing = np.array(list(reversed(image.GetSpacing())), dtype=np.float64)
    vox = world_to_original_voxel(
        origin + np.array([70.0, 180.0, 220.0]) * spacing, case.meta
    )[0]
    z, y, x = int(round(vox[0])), int(round(vox[1])), int(round(vox[2]))
    c1 = make_candidate("c1", origin, spacing, (z * spacing[0], y * spacing[1], x * spacing[2]), 5.1, 0.81)
    c2 = make_candidate("c2", origin, spacing, (z * spacing[0], (y + 12) * spacing[1], x * spacing[2]), 10.4, 0.63)
    win._on_analysis_finished(case, pd.DataFrame([c1, c2]), {"timing": {"inference_seconds": 12.3}}, {"checkpoint": "last.pt"})
    app.processEvents()

    check("загрузка: 2 кандидата DPN-26, исходные данные отделены от подтверждённых",
          win.table.rowCount() == 2
          and "Не указано" in win.table.item(0, 5).text()
          and not np.isfinite(win._detections.iloc[0]["physician_diameter_mm"]),
          f"doctor_size={win.table.item(0, 5).text()}, model_size={win.table.item(0, 4).text()}")
    check("без подтверждённых карточек рекомендации нет",
          win._expert_result["raw_status"] == "no_confirmed_findings"
          and win._expert_result["recommendation"] is None,
          str(win._expert_result["status"]))
    check("до завершения просмотра вывод предварительный",
          win._expert_result["conclusion_label"] == "Предварительный вывод"
          and win._expert_result["preliminary"] is True)

    # Ввод на уровне исследования — один раз.
    win.expert_age.setValue(55)
    win.expert_risk.set_current_code("low")
    win.chk_review_complete.setChecked(True)
    check("окончательный вывод после завершения просмотра",
          win._expert_result["conclusion_label"] == "Окончательный вывод")

    # Подтверждаем два узелка: один <6 мм, другой >8 мм.
    set_card(win, "c1", status="accepted", diameter=5.0, nodule_type="solid")
    set_card(win, "c2", status="accepted", diameter=10.0, nodule_type="solid")
    check("при двух узелках без ведущего рекомендация не формируется и авто-выбор по max не применяется",
          win._expert_result["raw_status"] == "insufficient_data"
          and win._expert_result["recommendation"] is None
          and "Ведущий" in win.txt_expert.toPlainText(),
          win._expert_result["explanation"][:160])

    # Врач указывает ведущий узелок c1 (меньший по диаметру, но более подозрительный).
    win._jump_to_candidate("c1")
    win.chk_card_leading.setChecked(True)
    check("ведущий узелок выбран врачом (не по максимальному диаметру/score)",
          win._expert_result["raw_status"] == "recommendation"
          and win._expert_result["rule_id"] == "gt0002"
          and win._expert_result["leading_candidate_id"] == "c1",
          str(win._expert_result["rule_id"]))
    check("объяснение перечисляет повлиявшие карточки, признаки и правило",
          "c1" in win._expert_result["explanation"]
          and "c2" in win._expert_result["explanation"]
          and "gt0002" in win._expert_result["explanation"]
          and "ведущий" in win._expert_result["explanation"].lower())
    sig_two = win._expert_signature
    payload_two = payload_for(win)
    pdf_two = build_report_pdf(payload_two)
    txt_two = pdf_text(pdf_two)
    check("PDF = экран: правила, подпись и объяснение совпадают при двух карточках",
          sig_two == payload_two["result_signature"]
          and sig_two in txt_two
          and "gt0002" in txt_two
          and win._expert_result["recommendation"] in txt_two,
          f"sig={sig_two}")

    # Отклоняем один узелок: число 2 -> 1, пересчёт без повторного DPN-26.
    set_card(win, "c2", status="rejected")
    check("отклонение узелка: число 2 -> 1 и пересчёт по оставшейся карточке",
          win._expert_inputs()["nodule_count"] == 1
          and win._expert_result["rule_id"] == "gt0002"
          and win._expert_result["leading_candidate_id"] is None
          and win._expert_signature != sig_two,
          f"rule={win._expert_result['rule_id']}, sig={win._expert_signature}")

    # Изменение диаметра через границы категорий: 5 -> 7 -> 9 мм.
    set_card(win, "c1", diameter=7.0)
    check("диаметр 7 мм -> правило gt0014 (6-8 мм)",
          win._expert_result["rule_id"] == "gt0014"
          and "7.00" in win.table.item(0, 5).text()
          and "7 мм" in win._expert_result["explanation"],
          f"rule={win._expert_result['rule_id']}")
    sig_7 = win._expert_signature
    payload_7 = payload_for(win)
    txt_7 = pdf_text(build_report_pdf(payload_7))
    check("PDF при 7 мм содержит актуальный расчёт, а не старый",
          sig_7 in txt_7 and "gt0014" in txt_7 and "gt0002" not in txt_7,
          f"sig={sig_7}")

    set_card(win, "c1", diameter=9.0)
    check("диаметр 9 мм -> правило gt0017 (>8 мм)",
          win._expert_result["rule_id"] == "gt0017"
          and win._expert_signature != sig_7,
          f"rule={win._expert_result['rule_id']}")
    payload_9 = payload_for(win)
    txt_9 = pdf_text(build_report_pdf(payload_9))
    check("PDF при 9 мм = экран",
          win._expert_signature in txt_9 and "gt0017" in txt_9,
          f"sig={win._expert_signature}")

    # Ручное добавление узелка на срезе.
    win.btn_add_nodule.setChecked(True)
    check("режим добавления включает выбор точки на срезе", win.slice_label.point_picking)
    win._on_slice_clicked(win.slice_label.width() / 2, win.slice_label.height() / 2)
    manual = win._current_candidate_id
    row = win._detections[win._detections["candidate_id"] == manual].iloc[0]
    check("добавлен узелок без оценки нейросети",
          manual == "m1" and str(row["source"]) == SOURCE_PHYSICIAN
          and not np.isfinite(row["score"]) and not np.isfinite(row["diameter_mm"]),
          f"id={manual}, source={row['source']}")
    check("при добавлении без обязательных полей указана конкретная карточка",
          win._expert_result["raw_status"] == "insufficient_data"
          and any(m["candidate_id"] == "m1" and "Диаметр" in m["field"]
                  for m in win._expert_result["missing_card_fields"]),
          str(win._expert_result["missing_card_fields"]))
    set_card(win, "m1", diameter=7.0, nodule_type="solid")
    check("заполненная карточка врача участвует в расчёте (нужен ведущий при разных категориях)",
          win._expert_inputs()["nodule_count"] == 2
          and win._expert_result["raw_status"] == "insufficient_data"
          and any(m["candidate_id"] == "Исследование" and "Ведущий" in m["field"]
                  for m in win._expert_result["missing_card_fields"]),
          str(win._expert_result["missing_card_fields"]))
    # При разных категориях (9 мм gt8 и 7 мм 6to8) ведущий укажет врач.
    win._jump_to_candidate("m1")
    win.chk_card_leading.setChecked(True)
    check("ручной узелок может быть назначен ведущим",
          win._expert_result["rule_id"] == "gt0025"
          and win._expert_result["leading_candidate_id"] == "m1",
          f"rule={win._expert_result['rule_id']}")
    payload_manual = payload_for(win)
    txt_manual = pdf_text(build_report_pdf(payload_manual))
    check("PDF сохраняет источник «Добавлен врачом» и объяснение",
          "Добавлен врачом" in txt_manual and "gt0025" in txt_manual
          and win._expert_signature in txt_manual)

    # Отсутствие обязательного признака (одиночный субсолидный без ground_glass/part_solid).
    set_card(win, "m1", status="rejected")
    set_card(win, "c1", nodule_type="subsolid", subsolid="clear")
    check("отсутствие обязательного признака субсолидного указано по карточке",
          win._expert_result["raw_status"] == "insufficient_data"
          and any(m["candidate_id"] == "c1" and "Признак" in m["field"]
                  for m in win._expert_result["missing_card_fields"]),
          str(win._expert_result["missing_card_fields"]))

    # Отклонение всех кандидатов.
    for cid in ["c1", "c2", "m1"]:
        set_card(win, cid, status="rejected")
    check("отклонение всех находок: рекомендация по ведению не формируется",
          win._expert_result["raw_status"] == "no_confirmed_findings"
          and win._expert_result["recommendation"] is None
          and win._expert_inputs()["nodule_count"] == 0)
    payload_empty = payload_for(win)
    txt_empty = pdf_text(build_report_pdf(payload_empty))
    check("PDF без подтверждённых находок не содержит старую рекомендацию",
          "Подтверждённых находок нет" in txt_empty
          and "Рекомендация сформирована" not in txt_empty)

    check("исходные данные DPN-26 не перезапускались при пересчётах",
          win._worker is None and win.table.item(0, 3).text() == "0.8100"
          and win.table.item(0, 4).text() == "5.10")
    win.close()
    print("\nошибок:", len(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
