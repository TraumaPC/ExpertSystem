"""Проверка генерации PDF-отчёта на русском языке."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import DISCLAIMER
from app.core.fleischner import evaluate_fleischner, localize_rule_result
from app.core.report import build_report_payload, build_report_pdf


def main() -> int:
    expert = localize_rule_result(evaluate_fleischner({
        "nodule_type": "solid",
        "nodule_count": "single",
        "risk_level": "low",
        "size_mm": 7.0,
        "age_years": 55,
    }))
    payload = build_report_payload(
        source_path="smoke-test.mhd",
        source_format="MetaImage (.mhd)",
        case_id="smoke",
        study_date="23.12.2026",
        generated_at="23.12.2026 12:00:00",
        checkpoint_meta={"checkpoint": "last.pt", "config": "luna16_dpn26.json", "device": "cpu"},
        detections=[{
            "candidate_id": "c1",
            "review_status": "accepted",
            "score": 0.87,
            "diameter_mm": 7.2,
            "physician_diameter_mm": 7.0,
            "coordX": 10.0,
            "coordY": 20.0,
            "coordZ": 30.0,
            "physician_comment": "проверено врачом",
        }],
        expert_inputs={"nodule_type": "solid", "nodule_count": "single", "risk_level": "low", "size_mm": 7.0},
        expert_result=expert,
        disclaimer=DISCLAIMER,
        limitations=["Исследовательский прототип; проверка врачом обязательна."],
    )
    pdf = build_report_pdf(payload)
    out = ROOT / "tests" / "smoke_report.pdf"
    out.write_bytes(pdf)
    print("pdf_bytes", len(pdf))
    print("cyrillic_font_embedded", b"/FontFile2" in pdf)
    print("status", expert.get("status"))
    print("rule", expert.get("rule_id"))
    return 0 if pdf.startswith(b"%PDF") and b"/FontFile2" in pdf else 1


if __name__ == "__main__":
    raise SystemExit(main())
