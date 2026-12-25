"""Генерация PDF-отчёта на русском языке со встроенным кириллическим шрифтом."""
from __future__ import annotations

import math as _math
from io import BytesIO
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .fleischner import RU_FIELD_LABEL, RU_FIELD_VALUE, format_input_value

_FONT_REGULAR = "ExpertSystemCyr"
_FONT_BOLD = "ExpertSystemCyrBold"
_FONTS_REGISTERED = False


def _font_candidates(bold: bool = False) -> list[Path]:
    names = ["DejaVuSans-Bold.ttf", "arialbd.ttf", "calibrib.ttf"] if bold else [
        "DejaVuSans.ttf", "arial.ttf", "calibri.ttf"
    ]
    roots: list[Path] = [Path(r"C:\Windows\Fonts")]
    try:
        import matplotlib
        roots.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf")
    except Exception:
        pass
    out: list[Path] = []
    for root in roots:
        for name in names:
            p = root / name
            if p.is_file():
                out.append(p)
    return out


def _ensure_fonts() -> tuple[str, str]:
    global _FONTS_REGISTERED
    if not _FONTS_REGISTERED:
        for font_name, bold in ((_FONT_REGULAR, False), (_FONT_BOLD, True)):
            path = next((p for p in _font_candidates(bold)), None)
            if path is None:
                raise RuntimeError(
                    "Не найден шрифт с поддержкой кириллицы (DejaVuSans / Arial / Calibri). "
                    "Установите matplotlib или проверьте папку C:\\Windows\\Fonts."
                )
            pdfmetrics.registerFont(TTFont(font_name, str(path)))
        pdfmetrics.registerFontFamily(_FONT_REGULAR, normal=_FONT_REGULAR, bold=_FONT_BOLD)
        _FONTS_REGISTERED = True
    return _FONT_REGULAR, _FONT_BOLD


def _styles(font: str, bold: str):
    styles = getSampleStyleSheet()
    for name in ("Normal", "Title", "Heading2", "Heading3"):
        styles[name].fontName = font
        styles[name].leading = styles[name].fontSize * 1.25
    styles["Title"].fontName = bold
    styles["Title"].fontSize = 14
    styles["Heading2"].fontName = bold
    styles["Heading2"].fontSize = 11
    styles["Heading3"].fontName = bold
    styles["Heading3"].fontSize = 9.5
    styles.add(ParagraphStyle(name="Small", parent=styles["Normal"], fontName=font, fontSize=8, leading=10))
    styles.add(ParagraphStyle(name="SmallBold", parent=styles["Small"], fontName=bold))
    styles.add(ParagraphStyle(
        name="SmallGrey", parent=styles["Small"], textColor=colors.HexColor("#444444")
    ))
    styles.add(ParagraphStyle(
        name="Warn", parent=styles["Small"], fontName=bold, textColor=colors.HexColor("#8a1c1c")
    ))
    return styles


def _p(text: Any, style):
    if text is None:
        text = ""
    text = str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>")
    return Paragraph(text, style)


def _table(data, col_widths=None, header=True, font=_FONT_REGULAR, bold=_FONT_BOLD):
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [
        ("FONTNAME", (0, 0), (-1, -1), font),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f9fc")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]
    if header and data:
        style += [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9eef5")),
            ("FONTNAME", (0, 0), (-1, 0), bold),
        ]
    t.setStyle(TableStyle(style))
    return t


STATUS_RU = {
    "pending": "Не проверен",
    "accepted": "Подтверждён",
    "rejected": "Отклонён",
}

UNKNOWN = "Не указано"


def _status_ru(value: Any) -> str:
    return STATUS_RU.get(str(value), str(value or UNKNOWN))


def _fmt_float(value: Any, digits: int = 2) -> str:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return UNKNOWN
    if not _math.isfinite(num):
        return UNKNOWN
    return f"{num:.{digits}f}"


def _fmt_str(value: Any) -> str:
    if value is None or value == "":
        return UNKNOWN
    try:
        if not _math.isfinite(float(value)):
            return UNKNOWN
    except (TypeError, ValueError):
        pass
    return str(value)


def _source_ru(value: Any) -> str:
    text = str(value or "")
    if "врач" in text.lower():
        return "Добавлен врачом"
    return text or "DPN-26 (DeepLung)"


def build_report_payload(
    *,
    source_path: str,
    source_format: str,
    case_id: str,
    study_date: str,
    generated_at: str,
    checkpoint_meta: dict[str, Any],
    detections: list[dict[str, Any]],
    expert_inputs: dict[str, Any],
    expert_result: dict[str, Any],
    disclaimer: str,
    limitations: list[str],
    result_signature: str = "",
) -> dict[str, Any]:
    """Assemble a Russian report payload from the current session state."""
    return {
        "disclaimer": disclaimer,
        "meta": {
            "generated_at": generated_at,
            "study_date": study_date,
            "source": source_path,
            "source_format": source_format,
            "case_id": case_id,
            "model_name": "DeepLung DPN-26 (3D DPN)",
            "checkpoint": checkpoint_meta.get("checkpoint", ""),
            "config": checkpoint_meta.get("config", ""),
            "device": checkpoint_meta.get("device", ""),
            "result_signature": result_signature,
        },
        "findings": detections,
        "expert": expert_result,
        "expert_inputs": expert_inputs,
        "expert_source": expert_result.get("source", {}),
        "result_signature": result_signature,
        "limitations": limitations,
    }


def build_report_pdf(payload: dict[str, Any]) -> bytes:
    """Build a fully Russian PDF with embedded Cyrillic TTF font."""
    font, bold = _ensure_fonts()
    styles = _styles(font, bold)
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title="Отчёт по анализу КТ лёгких (исследовательский прототип)",
        author="Модуль экспертной системы",
    )
    story: list[Any] = []

    story.append(Paragraph("Модуль экспертной системы — отчёт по анализу КТ лёгких", styles["Title"]))
    story.append(Spacer(1, 2 * mm))
    story.append(_p("Исследовательский прототип, не медицинское изделие.", styles["Warn"]))
    story.append(_p(payload.get("disclaimer", ""), styles["SmallGrey"]))
    story.append(Spacer(1, 2 * mm))

    meta = payload.get("meta", {})
    meta_rows = [
        ["Поле", "Значение"],
        ["Дата исследования", meta.get("study_date", "Не указана")],
        ["Дата и время формирования отчёта", meta.get("generated_at", "")],
        ["Файл КТ", meta.get("source", "")],
        ["Формат входа", meta.get("source_format", "")],
        ["Идентификатор серии", meta.get("case_id", "")],
        ["Модель", meta.get("model_name", "")],
        ["Файл весов (checkpoint)", meta.get("checkpoint", "")],
        ["Файл конфигурации", meta.get("config", "")],
        ["Устройство вычислений", meta.get("device", "")],
    ]
    story.append(Paragraph("1. Исходные данные и модель", styles["Heading2"]))
    story.append(_table([[_p(c, styles["Small"]) for c in row] for row in meta_rows], col_widths=[55 * mm, 125 * mm], font=font, bold=bold))
    story.append(Spacer(1, 3 * mm))

    findings = payload.get("findings", [])
    confirmed = [f for f in findings if f.get("review_status") == "accepted"]
    story.append(Paragraph("2. Карточки находок и подтверждённые измерения", styles["Heading2"]))
    story.append(_p(
        "Исходные координаты, диаметр и оценка DPN-26 сохранены отдельно от подтверждённого врачом "
        "размера, типа узелка и комментария. Оценка модели (score) — выход детектора DeepLung после "
        "постобработки; это НЕ вероятность рака и НЕ диагноз. В экспертном расчёте участвуют только "
        "карточки со статусом «Подтверждён».",
        styles["SmallGrey"],
    ))
    story.append(Spacer(1, 1 * mm))

    def _type_ru(value: Any) -> str:
        return RU_FIELD_VALUE.get(str(value), _fmt_str(value))

    conf_header = ["ID", "Источник", "Размер (врач), мм", "Тип узелка", "Признак", "Координаты X/Y/Z, мм", "Комментарий"]
    conf_widths = [10 * mm, 24 * mm, 21 * mm, 18 * mm, 27 * mm, 36 * mm, 44 * mm]
    if confirmed:
        rows = [conf_header]
        for f in confirmed:
            rows.append([
                _fmt_str(f.get("candidate_id")),
                _source_ru(f.get("source")),
                _fmt_float(f.get("physician_diameter_mm")),
                _type_ru(f.get("nodule_type")),
                _type_ru(f.get("subsolid_features")),
                f"({_fmt_float(f.get('coordX'))}, {_fmt_float(f.get('coordY'))}, {_fmt_float(f.get('coordZ'))})",
                _fmt_str(f.get("physician_comment")),
            ])
        story.append(_table([[_p(c, styles["Small"]) for c in row] for row in rows], col_widths=conf_widths, font=font, bold=bold))
    else:
        story.append(_p("Подтверждённых находок нет: рекомендация по ведению узелка не формируется.", styles["Small"]))
    story.append(Spacer(1, 2 * mm))

    story.append(Paragraph("Все находки (включая отклонённые и не проверенные)", styles["Heading3"]))
    all_header = ["ID", "Источник", "Статус", "Оценка модели", "Размер модели, мм", "Размер (врач), мм", "Координаты X/Y/Z, мм", "Комментарий"]
    all_widths = [10 * mm, 22 * mm, 22 * mm, 18 * mm, 21 * mm, 21 * mm, 34 * mm, 32 * mm]
    if findings:
        rows = [all_header]
        for f in findings:
            rows.append([
                _fmt_str(f.get("candidate_id")),
                _source_ru(f.get("source")),
                _status_ru(f.get("review_status")),
                _fmt_float(f.get("score"), 4),
                _fmt_float(f.get("diameter_mm")),
                _fmt_float(f.get("physician_diameter_mm")),
                f"({_fmt_float(f.get('coordX'))}, {_fmt_float(f.get('coordY'))}, {_fmt_float(f.get('coordZ'))})",
                _fmt_str(f.get("physician_comment")),
            ])
        story.append(_table([[_p(c, styles["Small"]) for c in row] for row in rows], col_widths=all_widths, font=font, bold=bold))
    else:
        story.append(_p("Кандидаты отсутствуют (после порогов и фильтров модель не вернула находок).", styles["Small"]))
    story.append(Spacer(1, 3 * mm))

    story.append(Paragraph("3. Модуль экспертной системы (Fleischner, локальная версия LNDB v1)", styles["Heading2"]))
    expert = payload.get("expert", {})
    signature = payload.get("result_signature") or payload.get("meta", {}).get("result_signature", "")
    expert_rows = [["Поле", "Значение"]]
    for key, label in [
        ("status", "Статус"),
        ("conclusion_label", "Характер вывода"),
        ("recommendation", "Результат / рекомендация"),
        ("rule_id", "Идентификатор правила"),
        ("rule_name", "Название правила"),
        ("explanation", "Объяснение"),
        ("missing_fields", "Недостающие данные"),
        ("missing_card_fields", "Недостающие поля карточек"),
        ("warnings", "Предупреждения"),
    ]:
        value = expert.get(key)
        if isinstance(value, list):
            value = "; ".join(
                f"Карточка {v['candidate_id']}: {v['field']}" if isinstance(v, dict) else str(v)
                for v in value
            ) if value else "Нет"
        expert_rows.append([label, value or UNKNOWN])
    if signature:
        expert_rows.append(["Подпись расчёта (экран = PDF)", signature])
    story.append(_table([[_p(c, styles["Small"]) for c in row] for row in expert_rows], col_widths=[52 * mm, 128 * mm], font=font, bold=bold))
    story.append(Spacer(1, 2 * mm))

    inputs = payload.get("expert_inputs", {})
    input_rows = [["Входной признак", "Значение"]]
    for key, value in inputs.items():
        label = RU_FIELD_LABEL.get(key, key)
        display_value = format_input_value(key, value)
        if isinstance(value, str) and value in RU_FIELD_VALUE:
            display_value = RU_FIELD_VALUE[value]
        input_rows.append([label, display_value])
    story.append(Paragraph("Данные исследования (число и признаки узелков — из подтверждённых карточек)", styles["Heading3"]))
    story.append(_table([[_p(c, styles["Small"]) for c in row] for row in input_rows], col_widths=[70 * mm, 110 * mm], font=font, bold=bold))
    story.append(Spacer(1, 2 * mm))

    source = payload.get("expert_source", {})
    source_rows = [["Источник / поле", "Значение"]]
    for key, label in [
        ("guideline_id", "Идентификатор руководства"),
        ("guideline_version", "Версия правил"),
        ("reference", "Первоисточник"),
    ]:
        source_rows.append([label, source.get(key, "") or UNKNOWN])
    files = source.get("source_files", {})
    for key, value in files.items():
        source_rows.append([f"Файл правил ({key})", value])
    basis = (source.get("applicability") or {}).get("selection_basis", {}).get("multiple_nodules")
    if basis:
        source_rows.append(["Выбор определяющего узелка", basis])
    story.append(Paragraph("Источник и версия правил", styles["Heading3"]))
    story.append(_table([[_p(c, styles["Small"]) for c in row] for row in source_rows], col_widths=[55 * mm, 125 * mm], font=font, bold=bold))
    story.append(Spacer(1, 3 * mm))

    story.append(Paragraph("4. Исследовательский статус и ограничения", styles["Heading2"]))
    story.append(_p(
        "Отчёт сформирован исследовательским прототипом. Он не является медицинским диагнозом "
        "и не может служить единственным основанием для клинического решения. "
        "Все находки, введённые признаки и сформированный вывод требуют проверки врачом.",
        styles["Small"],
    ))
    for item in payload.get("limitations", []):
        story.append(_p(f"• {item}", styles["Small"]))
    story.append(Spacer(1, 2 * mm))
    story.append(_p("Проверка врачом: ____________________________  Дата: ______________", styles["Small"]))
    story.append(Spacer(1, 2 * mm))
    story.append(_p(f"Сформировано: {meta.get('generated_at', '')}", styles["SmallGrey"]))

    doc.build(story)
    return buf.getvalue()
