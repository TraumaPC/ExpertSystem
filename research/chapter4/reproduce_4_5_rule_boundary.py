"""Раздел 4.5: проверка границы 6 мм в реальном интерфейсе PySide6.

Запуск: python research\\chapter4\\reproduce_4_5_rule_boundary.py

Учебный случай задаётся через виджеты DesktopWindow: возраст 62 года,
одиночный солидный узелок, низкий риск, исключения отсутствуют, просмотр
завершён. Сначала вводится 5,99 мм, затем 6,00 мм (SizeSpinBox: 2 знака,
шаг 0,1 — округления ввода нет). Вывод пересчитывается сигналами виджетов
автоматически. Кадры — QWidget.grab() области формы и результата.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import QPoint, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QScrollArea

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT.parent / "DeepLung")):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.ui.desktop_app import DesktopWindow
from app.core.fleischner import RU_RECOMMENDATION

OUT = Path(__file__).resolve().parent
SHOTS = OUT / "screenshots"


def process_paint(app: QApplication) -> None:
    app.processEvents()
    QTimer.singleShot(120, app.quit)
    app.exec()


def compose_pair(left: QPixmap, right: QPixmap,
                 title_left: str, title_right: str, info: str) -> QPixmap:
    header_h, gap = 74, 12
    out = QPixmap(left.width() + right.width() + gap, max(left.height(), right.height()) + header_h)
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
    painter.drawText(8, 42, info)
    painter.drawText(left.width() + gap + 8, 42, info)
    painter.drawText(8, 60, "Учебный случай (не данные КТ/модели): возраст 62, одиночный солидный, низкий риск, исключений нет")
    painter.drawText(left.width() + gap + 8, 60,
                     "Учебный случай (не данные КТ/модели): возраст 62, одиночный солидный, низкий риск, исключений нет")
    painter.drawPixmap(0, header_h, left)
    painter.drawPixmap(left.width() + gap, header_h, right)
    painter.end()
    return out


def snapshot_state(win: DesktopWindow) -> dict[str, Any]:
    return {
        "entered_size_mm": win.card_diameter.value(),
        "entered_size_text": win.card_diameter.text(),
        "table_physician_size_mm": win.table.item(0, 5).text(),
        "status": win.card_status.current_code(),
        "nodule_type": win.card_type.current_code(),
        "age_years": win.expert_age.value(),
        "risk_level": win.expert_risk.current_code(),
        "exclusions": {
            "lung_cancer_screening": win.chk_screening.isChecked(),
            "known_primary_cancer": win.chk_primary.isChecked(),
            "immunocompromised": win.chk_immuno.isChecked(),
        },
        "review_complete": win.chk_review_complete.isChecked(),
        "rule_id": win._expert_result.get("rule_id"),
        "recommendation": win._expert_result.get("recommendation"),
        "rule_name": win._expert_result.get("rule_name"),
        "conclusion_label": win._expert_result.get("conclusion_label"),
        "signature": win._expert_signature,
        "screen_text": win.txt_expert.toPlainText(),
    }


def main() -> int:
    SHOTS.mkdir(parents=True, exist_ok=True)
    app = QApplication([])
    win = DesktopWindow()
    win.resize(1500, 1000)
    win.show()
    process_paint(app)

    # Одна учебная карточка; все экспертные признаки выставляются через реальные виджеты.
    win._detections = pd.DataFrame([{
        "candidate_id": "t1",
        "source": "Учебный случай",
        "review_status": "pending",
        "score": np.nan,
        "diameter_mm": np.nan,
        "physician_diameter_mm": 5.99,
        "nodule_type": None,
        "subsolid_features": None,
        "physician_comment": "Учебный случай: проверка границы 6 мм",
        "is_leading": False,
        "coordX": np.nan, "coordY": np.nan, "coordZ": np.nan,
    }])
    win._fill_table()
    win._jump_to_candidate("t1")
    win.table.cellWidget(0, 2).setCurrentIndex(1)  # «Подтверждён»
    win.card_type.set_current_code("solid")
    win.expert_age.setValue(62)
    win.expert_risk.set_current_code("low")
    win.chk_review_complete.setChecked(True)
    win.chk_screening.setChecked(False)
    win.chk_primary.setChecked(False)
    win.chk_immuno.setChecked(False)
    win.card_diameter.setValue(5.99)  # сигнал виджета -> _on_card_field_changed -> _evaluate_expert
    process_paint(app)

    scroll = win.findChild(QScrollArea)
    scroll.verticalScrollBar().setValue(180)  # карточка + форма исследования + результат
    process_paint(app)
    vp = scroll.viewport().rect()
    for widget in (win.card_diameter, win.card_type, win.card_status,
                   win.expert_age, win.expert_risk, win.txt_expert):
        rect = widget.rect().translated(widget.mapTo(scroll.viewport(), QPoint(0, 0)))
        assert vp.contains(rect), f"Виджет {widget.objectName()} не полностью виден на кадре: {rect}"
    doc = win.txt_expert.document()
    key_blocks = [doc.findBlockByNumber(i).text() for i in range(4)]
    visible_text = "\n".join(key_blocks)
    assert "Рекомендация:" in visible_text and "Сработавшее правило:" in visible_text
    state_599 = snapshot_state(win)
    assert state_599["entered_size_mm"] == 5.99
    assert state_599["rule_id"] == "gt0002"
    assert state_599["recommendation"] == RU_RECOMMENDATION["gt0002"]
    assert state_599["age_years"] == 62 and state_599["risk_level"] == "low"
    assert state_599["nodule_type"] == "solid" and state_599["status"] == "accepted"
    assert not any(state_599["exclusions"].values())
    frame_599 = scroll.viewport().grab()

    # Меняем ТОЛЬКО размер через реальное поле; повторного ручного вызова расчёта нет.
    win.card_diameter.setValue(6.00)
    process_paint(app)
    state_600 = snapshot_state(win)
    assert state_600["entered_size_mm"] == 6.00
    assert state_600["rule_id"] == "gt0014"
    assert state_600["recommendation"] == RU_RECOMMENDATION["gt0014"]
    assert state_600["signature"] != state_599["signature"]
    frame_600 = scroll.viewport().grab()

    info = ("SizeSpinBox: 2 знака после запятой, шаг 0,1 мм (ввод не округляется); "
            "пересчёт автоматический по сигналу поля")
    pair = compose_pair(
        frame_599, frame_600,
        "Размер 5,99 мм (<6 мм) — gt0002",
        "Размер 6,00 мм (6–8 мм) — gt0014",
        info,
    )
    path = SHOTS / "03_rule_boundary.png"
    if not pair.save(str(path), "PNG"):
        raise RuntimeError("Не удалось сохранить 03_rule_boundary.png")

    protocol = {
        "case_type": "учебный (задан в интерфейсе, не из КТ и не от модели DPN-26)",
        "age_years": 62,
        "nodule_count": 1,
        "nodule_type": "solid",
        "risk_level": "low",
        "exclusions": state_599["exclusions"],
        "review_complete": True,
        "input_widget": "SizeSpinBox (2 decimals, step 0.1): округление ввода не требуется",
        "recalculation": "автоматическая через _on_card_field_changed -> _evaluate_expert; ручной пересчёт не вызывался",
        "before_6mm": state_599,
        "at_6mm": state_600,
        "screenshot": "screenshots/03_rule_boundary.png",
    }
    (OUT / "4_5_rule_boundary_protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"5.99 мм -> {state_599['rule_id']}: {state_599['recommendation']}")
    print(f"6.00 мм -> {state_600['rule_id']}: {state_600['recommendation']}")
    print(f"Снимок {path.name}: {pair.width()}x{pair.height()}")
    win.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
