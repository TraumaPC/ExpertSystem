"""Fleischner 2017 incidental pulmonary nodule rule engine.

Source of truth (local, in workspace):
- GDL2 guideline: Diplom reference/LNDB/guidelines/Fleischner_Society_Guidelines_for_Incidental_Pulmonary_Nodules.v1.gdl2.json
- Archetype: Diplom reference/LNDB/archetypes/openEHR-EHR-OBSERVATION.fleischner_society_guidelines_for_incidental_pulmonary_nodules.v0.adl
- Test fixture: Diplom reference/LNDB/guidelines/Fleischner_Society_Guidelines_for_Incidental_Pulmonary_Nodules.v1.test.yml
- Reference cited by the guideline: MacMahon H et al. Radiology. 2017;284(1):228-243.

This implementation intentionally supports ONLY the cases encoded by that GDL2
rule file. It does not attempt to cover the whole Fleischner 2017 publication.
If inputs are missing or outside supported combinations, it returns no
recommendation and explains why.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any
import json

from .config import FLEISCHNER_ARCHETYPE, FLEISCHNER_GDL2, FLEISCHNER_TEST


GUIDELINE_ID = "Fleischner_Society_Guidelines_for_Incidental_Pulmonary_Nodules.v1"
GUIDELINE_VERSION = "v1 (local LNDB GDL2 file)"
GUIDELINE_REFERENCE = (
    "MacMahon H, Naidich DP, Goo JM, et al. Guidelines for Management of Incidental "
    "Pulmonary Nodules Detected on CT Images: From the Fleischner Society 2017. "
    "Radiology. 2017;284(1):228-243."
)
SOURCE_FILES = {
    "gdl2": str(FLEISCHNER_GDL2),
    "archetype": str(FLEISCHNER_ARCHETYPE),
    "test_fixture": str(FLEISCHNER_TEST),
}

APPLICABILITY = {
    "applies_to": [
        "Случайно выявленные лёгочные узелки на КТ (incidental pulmonary nodules).",
        "Пациенты >= 35 лет (как указано в guideline use).",
        "Узлы solid или subsolid, single/multiple, по параметрам, закодированным в LNDB v1.",
    ],
    "does_not_apply_to": [
        "Скрининг рака лёгкого.",
        "Пациенты с известной первичной опухолью.",
        "Иммуносупрессия.",
        "Пациенты моложе 35 лет (требуется отдельная оценка).",
        "Случаи, где не хватает данных для выбранного правила.",
    ],
    "notes": [
        "Риск (low/high) задаётся клинически; система не вычисляет риск автоматически.",
        "Для subsolid nodules LNDB v1 покрывает только single+ground glass/part solid и multiple без детализации ground glass/part solid.",
        "Выбор самого подозрительного узла при множественных узлах должен делать врач.",
    ],
    "selection_basis": {
        "multiple_nodules": (
            "Локальный GDL2 (description.details.en.use): «Use most suspicious nodule as guide to management». "
            "Система не выбирает определяющий узелок автоматически по максимальному диаметру или оценке DPN-26: "
            "при разных категориях размера врач указывает наиболее подозрительный (ведущий) узелок; "
            "если все подтверждённые узелки попадают в одну категорию, выбор определяющего не требуется."
        ),
    },
}

SIZE_CATEGORIES_SOLID = {
    "lt6": "<6 mm (<100 mm³)",
    "6to8": "6-8 mm (100-250 mm³)",
    "gt8": ">8 mm (>250 mm³)",
}
SIZE_CATEGORIES_SUBSOLID = {
    "lt6": "<6 mm (<100 mm³)",
    "gte6": "≥6 mm (≥100 mm³)",
}


@dataclass
class RuleResult:
    status: str  # recommendation | insufficient_data | not_applicable | out_of_scope | no_confirmed_findings
    recommendation: str | None
    recommendation_group: str | None
    rule_id: str | None
    rule_name: str | None
    explanation: str
    applied_inputs: dict[str, Any]
    missing_fields: list[str]
    warnings: list[str]
    source: dict[str, Any]
    # Расширение для расчёта по карточкам подтверждённых находок.
    preliminary: bool = False
    confirmed_cards: list[dict[str, Any]] = field(default_factory=list)
    leading_candidate_id: str | None = None
    nodule_count: int = 0
    study_inputs: dict[str, Any] = field(default_factory=dict)
    missing_card_fields: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_russian_dict(self) -> dict[str, Any]:
        """Return a fully Russian-localized view for the interface and PDF."""
        return localize_rule_result(self)


def _base_source() -> dict[str, Any]:
    return {
        "guideline_id": GUIDELINE_ID,
        "guideline_version": GUIDELINE_VERSION,
        "reference": GUIDELINE_REFERENCE,
        "source_files": SOURCE_FILES,
        "applicability": APPLICABILITY,
    }


# Rule table mirrors the LNDB GDL2 file decisions.
RULES: list[dict[str, Any]] = [
    {
        "id": "gt0002",
        "name": "Solid, single/multiple, low risk, <6 mm",
        "when": {"nodule_type": "solid", "risk_level": "low", "solid_size": "lt6", "nodule_count": {"single", "multiple"}},
        "recommendation_group": "solid",
        "recommendation": "No routine follow-up",
        "explanation": "Солидный узел <6 мм при низком риске (одиночный или множественные): рутинное наблюдение не требуется.",
    },
    {
        "id": "gt0013",
        "name": "Solid, single/multiple, high risk, <6 mm",
        "when": {"nodule_type": "solid", "risk_level": "high", "solid_size": "lt6", "nodule_count": {"single", "multiple"}},
        "recommendation_group": "solid",
        "recommendation": "Optional CT at 12 months",
        "explanation": "Солидный узел <6 мм при высоком риске (одиночный или множественные): опционально КТ через 12 месяцев.",
    },
    {
        "id": "gt0014",
        "name": "Solid, single, low/high risk, 6-8 mm",
        "when": {"nodule_type": "solid", "nodule_count": "single", "solid_size": "6to8", "risk_level": {"low", "high"}},
        "recommendation_group": "solid",
        "recommendation": "CT at 6-12 months, then consider CT at 18-24 months",
        "explanation": "Одиночный солидный узел 6-8 мм (низкий или высокий риск): КТ через 6-12 мес, затем рассмотреть КТ через 18-24 мес.",
    },
    {
        "id": "gt0017",
        "name": "Solid, single, low/high risk, >8 mm",
        "when": {"nodule_type": "solid", "nodule_count": "single", "solid_size": "gt8", "risk_level": {"low", "high"}},
        "recommendation_group": "solid",
        "recommendation": "Consider CT at 3 months, PET/CT, or tissue sampling",
        "explanation": "Одиночный солидный узел >8 мм (низкий или высокий риск): рассмотреть КТ через 3 мес, ПЭТ/КТ или биопсию/тканевую верификацию.",
    },
    {
        "id": "gt0025",
        "name": "Solid, multiple, low risk, 6-8 mm or >8 mm",
        "when": {"nodule_type": "solid", "nodule_count": "multiple", "risk_level": "low", "solid_size": {"6to8", "gt8"}},
        "recommendation_group": "solid",
        "recommendation": "CT at 3-6 months, then consider CT at 18-24 months",
        "explanation": "Множественные солидные узлы, низкий риск, доминирующий узел 6-8 мм или >8 мм: КТ через 3-6 мес, затем рассмотреть КТ через 18-24 мес.",
    },
    {
        "id": "gt0026",
        "name": "Solid, multiple, high risk, 6-8 mm or >8 mm",
        "when": {"nodule_type": "solid", "nodule_count": "multiple", "risk_level": "high", "solid_size": {"6to8", "gt8"}},
        "recommendation_group": "solid",
        "recommendation": "CT at 3-6 months, then at 18-24 months",
        "explanation": "Множественные солидные узлы, высокий риск, доминирующий узел 6-8 мм или >8 мм: КТ через 3-6 мес, затем КТ через 18-24 мес.",
    },
    {
        "id": "gt0029",
        "name": "Subsolid, single, ground glass or part solid, <6 mm",
        "when": {"nodule_type": "subsolid", "nodule_count": "single", "subsolid_size": "lt6", "subsolid_features": {"ground_glass", "part_solid"}},
        "recommendation_group": "subsolid",
        "recommendation": "No routine follow-up",
        "explanation": "Одиночный субсолидный узел (ground glass или part solid) <6 мм: рутинное наблюдение не требуется.",
    },
    {
        "id": "gt0031",
        "name": "Subsolid, single, ground glass, >=6 mm",
        "when": {"nodule_type": "subsolid", "nodule_count": "single", "subsolid_features": "ground_glass", "subsolid_size": "gte6"},
        "recommendation_group": "subsolid",
        "recommendation": "CT at 6-12 months to confirm persistence, then CT every 2 years until 5 years",
        "explanation": "Одиночный ground-glass субсолидный узел >=6 мм: КТ через 6-12 мес для подтверждения персистенции, затем КТ каждые 2 года до 5 лет.",
    },
    {
        "id": "gt0032",
        "name": "Subsolid, single, part solid, >=6 mm",
        "when": {"nodule_type": "subsolid", "nodule_count": "single", "subsolid_features": "part_solid", "subsolid_size": "gte6"},
        "recommendation_group": "subsolid",
        "recommendation": "CT at 3-6 months to confirm persistence. If unchanged and solid component remains <6 mm, annual CT should be performed for 5 years",
        "explanation": "Одиночный part-solid субсолидный узел >=6 мм: КТ через 3-6 мес для подтверждения персистенции. Если без изменений и солидный компонент <6 мм — ежегодная КТ 5 лет.",
    },
    {
        "id": "gt0033",
        "name": "Subsolid, multiple, <6 mm",
        "when": {"nodule_type": "subsolid", "nodule_count": "multiple", "subsolid_size": "lt6"},
        "recommendation_group": "subsolid",
        "recommendation": "CT at 3-6 months. If stable, consider CT at 2 and 4 years",
        "explanation": "Множественные субсолидные узлы <6 мм: КТ через 3-6 мес; при стабильности рассмотреть КТ через 2 и 4 года.",
    },
    {
        "id": "gt0034",
        "name": "Subsolid, multiple, >=6 mm",
        "when": {"nodule_type": "subsolid", "nodule_count": "multiple", "subsolid_size": "gte6"},
        "recommendation_group": "subsolid",
        "recommendation": "CT at 3-6 months. Subsequent management based on the most suspicious nodule(s)",
        "explanation": "Множественные субсолидные узлы >=6 мм: КТ через 3-6 мес; дальнейшая тактика по наиболее подозрительному(ым) узлу(ам).",
    },
]


def normalize_size_mm(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v < 0 or v != v or v in (float("inf"), float("-inf")):
        return None
    return v


def solid_size_category(size_mm: float | None) -> str | None:
    if size_mm is None:
        return None
    if size_mm < 6:
        return "lt6"
    if size_mm <= 8:
        return "6to8"
    return "gt8"


def subsolid_size_category(size_mm: float | None) -> str | None:
    if size_mm is None:
        return None
    if size_mm < 6:
        return "lt6"
    return "gte6"


def _matches(rule_when: dict[str, Any], inputs: dict[str, Any]) -> bool:
    for key, expected in rule_when.items():
        actual = inputs.get(key)
        if isinstance(expected, set):
            if actual not in expected:
                return False
        else:
            if actual != expected:
                return False
    return True


def _required_fields(inputs: dict[str, Any]) -> list[str]:
    nodule_type = inputs.get("nodule_type")
    required = ["nodule_type", "nodule_count", "size_mm"]
    if nodule_type == "solid":
        required.append("risk_level")
    elif nodule_type == "subsolid":
        required.append("subsolid_size_category")
        # For single subsolid, feature is required by supported rules.
        if inputs.get("nodule_count") == "single":
            required.append("subsolid_features")
    return required


def _missing(inputs: dict[str, Any]) -> list[str]:
    missing = []
    for field in _required_fields(inputs):
        if inputs.get(field) in (None, "", "unknown"):
            missing.append(field)
    # size category derived
    if inputs.get("nodule_type") == "solid" and inputs.get("solid_size_category") is None:
        if "size_mm" not in missing:
            missing.append("solid_size_category")
    if inputs.get("nodule_type") == "subsolid" and inputs.get("subsolid_size_category") is None:
        if "size_mm" not in missing:
            missing.append("subsolid_size_category")
    return sorted(set(missing))


def evaluate_fleischner(inputs: dict[str, Any]) -> RuleResult:
    """Evaluate LNDB Fleischner v1 rules.

    Expected input keys (raw, before normalization also accepted):
    - nodule_type: solid|subsolid
    - nodule_count: single|multiple
    - size_mm: number
    - risk_level: low|high (required for solid)
    - subsolid_features: ground_glass|part_solid (required for single subsolid)
    - age_years: optional, used for applicability warning
    - known_primary_cancer: bool
    - immunocompromised: bool
    - lung_cancer_screening: bool
    """
    norm = dict(inputs)
    norm["size_mm"] = normalize_size_mm(inputs.get("size_mm"))
    norm["solid_size_category"] = solid_size_category(norm["size_mm"])
    norm["subsolid_size_category"] = subsolid_size_category(norm["size_mm"])
    warnings: list[str] = []

    # Applicability / exclusion checks.
    if inputs.get("lung_cancer_screening") is True:
        return RuleResult(
            status="out_of_scope",
            recommendation=None,
            recommendation_group=None,
            rule_id=None,
            rule_name=None,
            explanation="Правила Fleischner 2017 (в данной реализации) не применяются для скрининга рака лёгкого.",
            applied_inputs=norm,
            missing_fields=[],
            warnings=warnings,
            source=_base_source(),
        )
    if inputs.get("known_primary_cancer") is True:
        return RuleResult(
            status="out_of_scope",
            recommendation=None,
            recommendation_group=None,
            rule_id=None,
            rule_name=None,
            explanation="Правила не применяются при известной первичной опухоли (по ограничению guideline).",
            applied_inputs=norm,
            missing_fields=[],
            warnings=warnings,
            source=_base_source(),
        )
    if inputs.get("immunocompromised") is True:
        return RuleResult(
            status="out_of_scope",
            recommendation=None,
            recommendation_group=None,
            rule_id=None,
            rule_name=None,
            explanation="Правила не применяются при иммуносупрессии (по ограничению guideline).",
            applied_inputs=norm,
            missing_fields=[],
            warnings=warnings,
            source=_base_source(),
        )

    age = inputs.get("age_years")
    try:
        age_num = float(age) if age not in (None, "") else None
    except (TypeError, ValueError):
        age_num = None
    if age_num is not None and age_num < 35:
        return RuleResult(
            status="out_of_scope",
            recommendation=None,
            recommendation_group=None,
            rule_id=None,
            rule_name=None,
            explanation="Возраст < 35 лет: данная реализация Fleischner 2017 (incidental nodules) не применяется.",
            applied_inputs=norm,
            missing_fields=[],
            warnings=warnings,
            source=_base_source(),
        )
    if age_num is None:
        warnings.append("Возраст не указан. Guideline рассчитан на пациентов >=35 лет; применимость должна подтвердить врач.")

    missing = _missing(norm)
    if missing:
        return RuleResult(
            status="insufficient_data",
            recommendation=None,
            recommendation_group=None,
            rule_id=None,
            rule_name=None,
            explanation=(
                "Недостаточно данных для применения поддерживаемых правил Fleischner v1. "
                "Рекомендация не сформирована. Нужно заполнить: " + ", ".join(missing)
            ),
            applied_inputs=norm,
            missing_fields=missing,
            warnings=warnings,
            source=_base_source(),
        )

    # Build matching view.
    match_input = {
        "nodule_type": norm.get("nodule_type"),
        "nodule_count": norm.get("nodule_count"),
        "risk_level": norm.get("risk_level"),
        "solid_size": norm.get("solid_size_category"),
        "subsolid_size": norm.get("subsolid_size_category"),
        "subsolid_features": norm.get("subsolid_features"),
    }

    for rule in RULES:
        if _matches(rule["when"], match_input):
            return RuleResult(
                status="recommendation",
                recommendation=rule["recommendation"],
                recommendation_group=rule["recommendation_group"],
                rule_id=rule["id"],
                rule_name=rule["name"],
                explanation=rule["explanation"],
                applied_inputs=norm,
                missing_fields=[],
                warnings=warnings,
                source=_base_source(),
            )

    # No supported rule matched.
    return RuleResult(
        status="not_applicable",
        recommendation=None,
        recommendation_group=None,
        rule_id=None,
        rule_name=None,
        explanation=(
            "Комбинация признаков не покрыта поддерживаемыми правилами LNDB Fleischner v1. "
            "Рекомендация не сформирована. Требуется ручная оценка врачом."
        ),
        applied_inputs=norm,
        missing_fields=[],
        warnings=warnings,
        source=_base_source(),
    )


# ---------------------------------------------------------------------------
# Расчёт по карточкам подтверждённых находок (единый процесс с UI и PDF)
# ---------------------------------------------------------------------------
CARD_FIELD_LABEL = {
    "physician_diameter_mm": "Диаметр, подтверждённый врачом (мм)",
    "nodule_type": "Тип узелка",
    "subsolid_features": "Признак субсолидного узелка",
    "risk_level": "Уровень клинического риска",
    "leading_candidate_id": "Ведущий (наиболее подозрительный) узелок",
}


def _size_category_label(nodule_type: str | None, size_mm: float | None) -> str:
    cat = solid_size_category(size_mm) if nodule_type == "solid" else subsolid_size_category(size_mm)
    return RU_FIELD_VALUE.get(cat, "Не указано") if cat else "Не указано"


def _empty_study_result(
    *,
    status: str,
    explanation: str,
    study_inputs: dict[str, Any],
    confirmed_cards: list[dict[str, Any]],
    preliminary: bool,
    missing_fields: list[str] | None = None,
    missing_card_fields: list[dict[str, str]] | None = None,
    warnings: list[str] | None = None,
    leading_candidate_id: str | None = None,
) -> RuleResult:
    return RuleResult(
        status=status,
        recommendation=None,
        recommendation_group=None,
        rule_id=None,
        rule_name=None,
        explanation=explanation,
        applied_inputs=study_inputs,
        missing_fields=missing_fields or [],
        warnings=warnings or [],
        source=_base_source(),
        preliminary=preliminary,
        confirmed_cards=confirmed_cards,
        leading_candidate_id=leading_candidate_id,
        nodule_count=len(confirmed_cards),
        study_inputs=study_inputs,
        missing_card_fields=missing_card_fields or [],
    )


def evaluate_study(
    *,
    cards: list[dict[str, Any]],
    age_years: Any = None,
    risk_level: str | None = None,
    lung_cancer_screening: bool = False,
    known_primary_cancer: bool = False,
    immunocompromised: bool = False,
    leading_candidate_id: str | None = None,
    review_complete: bool = True,
) -> RuleResult:
    """Evaluate Fleischner v1 rules from confirmed nodule cards + study-level inputs.

    ``cards`` are unified nodule records (see ``app.ui.desktop_app``): table row,
    CT marker and expert module all read the same record. Only records with
    ``review_status == 'accepted'`` participate. Physician-confirmed diameter,
    nodule type and subsolid features come from each card; clinical risk, age
    and applicability flags are entered once per study.

    The number of nodules is derived (never entered manually). For several
    nodules the governing size category comes from the physician-designated
    most suspicious nodule (basis: local GDL2 ``use`` text), or from the
    common category when all nodules agree. The system never picks a governing
    nodule automatically by maximum diameter or DPN-26 score.
    """
    preliminary = not bool(review_complete)
    prefix = (
        "Предварительный вывод (просмотр находок не завершён). "
        if preliminary else "Окончательный вывод (просмотр завершён). "
    )
    confirmed = [c for c in (cards or []) if c.get("review_status") == "accepted"]
    study_inputs: dict[str, Any] = {
        "nodule_count": len(confirmed),
        "age_years": age_years if age_years not in (None, "", 0) else None,
        "risk_level": risk_level or None,
        "lung_cancer_screening": bool(lung_cancer_screening),
        "known_primary_cancer": bool(known_primary_cancer),
        "immunocompromised": bool(immunocompromised),
        "leading_candidate_id": leading_candidate_id or None,
    }
    summaries = [
        {
            "candidate_id": str(c.get("candidate_id", "")),
            "source": str(c.get("source") or "DPN-26 (DeepLung)"),
            "physician_diameter_mm": normalize_size_mm(c.get("physician_diameter_mm")),
            "nodule_type": c.get("nodule_type") or None,
            "subsolid_features": c.get("subsolid_features") or None,
            "physician_comment": str(c.get("physician_comment") or ""),
        }
        for c in confirmed
    ]
    warnings: list[str] = []
    if any(study_inputs[k] for k in ("lung_cancer_screening", "known_primary_cancer", "immunocompromised")):
        warnings.append("Установлено ограничение применимости Guidelines (скрининг / первичная опухоль / иммуносупрессия).")

    # Без подтверждённых находок рекомендация по ведению узелка не формируется.
    if not confirmed:
        return _empty_study_result(
            status="no_confirmed_findings",
            explanation=(
                prefix +
                "Подтверждённых находок нет: рекомендация по ведению узелка не формируется. "
                "Отметьте хотя бы один узелок статусом «Подтверждён» или добавьте узелок на срезе."
            ),
            study_inputs=study_inputs,
            confirmed_cards=summaries,
            preliminary=preliminary,
            warnings=warnings,
        )

    # Проверки применимости на уровне исследования (один раз на КТ).
    scope_messages = [
        ("lung_cancer_screening", "Правила Fleischner v1 (локальная LNDB-реализация) не применяются для скрининга рака лёгкого."),
        ("known_primary_cancer", "Правила не применяются при известной первичной опухоли (по ограничению guideline)."),
        ("immunocompromised", "Правила не применяются при иммуносупрессии (по ограничению guideline)."),
    ]
    for key, msg in scope_messages:
        if study_inputs[key]:
            return _empty_study_result(
                status="out_of_scope",
                explanation=prefix + msg,
                study_inputs=study_inputs,
                confirmed_cards=summaries,
                preliminary=preliminary,
                warnings=warnings,
            )
    try:
        age_num = float(age_years) if age_years not in (None, "") else None
    except (TypeError, ValueError):
        age_num = None
    if age_num is not None and age_num < 35:
        return _empty_study_result(
            status="out_of_scope",
            explanation=prefix + "Возраст < 35 лет: данная реализация Fleischner 2017 (incidental nodules) не применяется.",
            study_inputs=study_inputs,
            confirmed_cards=summaries,
            preliminary=preliminary,
            warnings=warnings,
        )
    if age_num is None:
        warnings.append("Возраст не указан. Guideline рассчитан на пациентов >=35 лет; применимость должна подтвердить врач.")

    count = len(confirmed)
    nodule_count = "single" if count == 1 else "multiple"
    study_inputs["nodule_count_code"] = nodule_count
    missing_card_fields: list[dict[str, str]] = []
    missing_fields: list[str] = []

    for card in summaries:
        cid = card["candidate_id"] or "без ID"
        if card["physician_diameter_mm"] is None:
            missing_card_fields.append({"candidate_id": cid, "field": "physician_diameter_mm"})
            missing_fields.append(f"Карточка {cid}: {CARD_FIELD_LABEL['physician_diameter_mm']}")
        if card["nodule_type"] not in {"solid", "subsolid"}:
            missing_card_fields.append({"candidate_id": cid, "field": "nodule_type"})
            missing_fields.append(f"Карточка {cid}: {CARD_FIELD_LABEL['nodule_type']}")
        elif card["nodule_type"] == "subsolid" and nodule_count == "single" and card["subsolid_features"] not in {"ground_glass", "part_solid"}:
            missing_card_fields.append({"candidate_id": cid, "field": "subsolid_features"})
            missing_fields.append(f"Карточка {cid}: {CARD_FIELD_LABEL['subsolid_features']}")

    types = {card["nodule_type"] for card in summaries}
    if "solid" in types and study_inputs["risk_level"] not in {"low", "high"}:
        missing_fields.append("Исследование: " + CARD_FIELD_LABEL["risk_level"])
        warnings.append("Клинический риск вводится один раз на исследование и задаётся врачом.")

    if missing_card_fields or any("риск" in m for m in missing_fields):
        lines = [f"Подтверждено узелков: {count}."]
        if missing_fields:
            lines.append("Недостающие данные: " + "; ".join(missing_fields) + ".")
        lines.append("Рекомендация не сформирована до заполнения указанных полей карточек/исследования.")
        return _empty_study_result(
            status="insufficient_data",
            explanation=prefix + " ".join(lines),
            study_inputs=study_inputs,
            confirmed_cards=summaries,
            preliminary=preliminary,
            missing_fields=missing_fields,
            missing_card_fields=missing_card_fields,
            warnings=warnings,
        )

    if len(types) > 1:
        detail = "; ".join(
            f"{c['candidate_id']}: {RU_FIELD_VALUE.get(c['nodule_type'], 'Не указано')}" for c in summaries
        )
        return _empty_study_result(
            status="not_applicable",
            explanation=(
                prefix +
                "Подтверждённые карточки имеют разные типы узелков (" + detail + "). "
                "Правила LNDB v1 применяются к однородной группе solid или subsolid: "
                "проверьте тип в карточках. Рекомендация не сформирована."
            ),
            study_inputs=study_inputs,
            confirmed_cards=summaries,
            preliminary=preliminary,
            warnings=warnings,
        )

    nodule_type = next(iter(types))
    size_key = "solid_size_category" if nodule_type == "solid" else "subsolid_size_category"
    for card in summaries:
        card[size_key] = (
            solid_size_category(card["physician_diameter_mm"])
            if nodule_type == "solid" else subsolid_size_category(card["physician_diameter_mm"])
        )
        card["size_category_label"] = _size_category_label(nodule_type, card["physician_diameter_mm"])

    # Выбор категории размера для правила при нескольких узелках.
    categories = {card[size_key] for card in summaries}
    selected: dict[str, Any] | None = None
    selection_basis = ""
    if count == 1:
        selected = summaries[0]
        selection_basis = "Одиночный подтверждённый узелок: категория размера берётся из его карточки."
    elif len(categories) == 1:
        cat_label = summaries[0]["size_category_label"]
        selection_basis = (
            f"Все {count} подтверждённых узелков попадают в одну категорию размера ({cat_label}); "
            "выбор определяющего узелка не требуется — правило одинаково для всех карточек."
        )
    else:
        if leading_candidate_id and any(c["candidate_id"] == leading_candidate_id for c in summaries):
            selected = next(c for c in summaries if c["candidate_id"] == leading_candidate_id)
            study_inputs["leading_candidate_id"] = selected["candidate_id"]
            selection_basis = (
                f"Наиболее подозрительный (ведущий) узелок указан врачом: карточка {selected['candidate_id']} "
                f"({selected['size_category_label']}). Основание выбора — локальный GDL2 "
                "«Use most suspicious nodule as guide to management»; "
                "система не выбирает узелок по максимальному диаметру или оценке DPN-26."
            )
        else:
            per_card = "; ".join(
                f"{c['candidate_id']}: {c['size_category_label']}" for c in summaries
            )
            missing_fields = ["Ведущий (наиболее подозрительный) узелок"]
            return _empty_study_result(
                status="insufficient_data",
                explanation=(
                    prefix +
                    f"Подтверждено узелков: {count}, и они попадают в разные категории размера ({per_card}). "
                    "Локальный GDL2 требует использовать наиболее подозрительный узелок как основу тактики "
                    "(«Use most suspicious nodule as guide to management»). "
                    "Укажите ведущий узелок вручную: система не выбирает его автоматически по диаметру или score. "
                    "Рекомендация не сформирована."
                ),
                study_inputs=study_inputs,
                confirmed_cards=summaries,
                preliminary=preliminary,
                missing_fields=missing_fields,
                missing_card_fields=[{"candidate_id": "", "field": "leading_candidate_id"}],
                warnings=warnings,
                leading_candidate_id=None,
            )

    applied_inputs = dict(study_inputs)
    applied_inputs["nodule_type"] = nodule_type
    applied_inputs["size_mm"] = selected["physician_diameter_mm"]
    applied_inputs[size_key] = selected[size_key]
    applied_inputs["leading_candidate_id"] = selected["candidate_id"] if count > 1 else None
    if nodule_type == "subsolid" and count == 1:
        applied_inputs["subsolid_features"] = selected["subsolid_features"]
    if nodule_type == "solid":
        applied_inputs["risk_level"] = study_inputs["risk_level"]

    match_input = {
        "nodule_type": nodule_type,
        "nodule_count": nodule_count,
        "risk_level": study_inputs["risk_level"],
        "solid_size": selected["solid_size_category"] if nodule_type == "solid" else None,
        "subsolid_size": selected["subsolid_size_category"] if nodule_type == "subsolid" else None,
        "subsolid_features": selected["subsolid_features"] if (nodule_type == "subsolid" and count == 1) else None,
    }
    rule = next((r for r in RULES if _matches(r["when"], match_input)), None)
    if rule is None:
        return _empty_study_result(
            status="not_applicable",
            explanation=(
                prefix +
                "Комбинация признаков не покрыта поддерживаемыми правилами LNDB Fleischner v1. "
                "Рекомендация не сформирована. Требуется ручная оценка врачом. " + selection_basis
            ),
            study_inputs=study_inputs,
            confirmed_cards=summaries,
            preliminary=preliminary,
            warnings=warnings,
            leading_candidate_id=selected["candidate_id"] if count > 1 else None,
        )

    card_lines = []
    for c in summaries:
        desc = f"{c['candidate_id']} ({c['source']}): {RU_FIELD_VALUE.get(c['nodule_type'], 'Не указано')}, {c['physician_diameter_mm']:g} мм ({c['size_category_label']})"
        if c["nodule_type"] == "subsolid" and c["subsolid_features"]:
            desc += f", {RU_FIELD_VALUE.get(c['subsolid_features'], c['subsolid_features'])}"
        card_lines.append(desc)
    explain = (
        prefix +
        "Подтверждено узелков: " + str(count) + " (" + RU_FIELD_VALUE[nodule_count] + "): " +
        "; ".join(card_lines) + ". " +
        selection_basis + " " +
        "Применены признаки: тип — " + RU_FIELD_VALUE[nodule_type] +
        ", категория размера — " + RU_FIELD_VALUE[selected[size_key]] +
        (", клинический риск — " + RU_FIELD_VALUE[study_inputs["risk_level"]] if nodule_type == "solid" else "") +
        (", признак — " + RU_FIELD_VALUE[selected["subsolid_features"]] if (nodule_type == "subsolid" and count == 1) else "") +
        ". Сработало правило " + rule["id"] + " («" + RU_RULE_NAME.get(rule["id"], rule["name"]) + "»): " +
        rule["explanation"]
    )
    if warnings:
        explain += " Предупреждения: " + "; ".join(warnings)
    return RuleResult(
        status="recommendation",
        recommendation=RU_RECOMMENDATION.get(rule["id"], rule["recommendation"]),
        recommendation_group=rule["recommendation_group"],
        rule_id=rule["id"],
        rule_name=RU_RULE_NAME.get(rule["id"], rule["name"]),
        explanation=explain,
        applied_inputs=applied_inputs,
        missing_fields=[],
        warnings=warnings,
        source=_base_source(),
        preliminary=preliminary,
        confirmed_cards=summaries,
        leading_candidate_id=selected["candidate_id"] if count > 1 else None,
        nodule_count=count,
        study_inputs=study_inputs,
        missing_card_fields=[],
    )


def load_guideline_metadata() -> dict[str, Any]:
    meta = {"source": _base_source(), "rules": []}
    try:
        gdl = json.loads(Path(FLEISCHNER_GDL2).read_text(encoding="utf-8"))
        meta["gdl_id"] = gdl.get("id")
        meta["gdl_version"] = gdl.get("gdl_version")
        details = ((gdl.get("description") or {}).get("details") or {}).get("en") or {}
        meta["purpose"] = details.get("purpose")
        meta["use"] = details.get("use")
        meta["misuse"] = details.get("misuse")
        meta["references"] = ((gdl.get("description") or {}).get("other_details") or {}).get("references")
    except Exception as exc:
        meta["metadata_error"] = repr(exc)
    for rule in RULES:
        meta["rules"].append({
            "id": rule["id"],
            "name": rule["name"],
            "recommendation_group": rule["recommendation_group"],
            "recommendation": rule["recommendation"],
            "when": {k: sorted(v) if isinstance(v, set) else v for k, v in rule["when"].items()},
        })
    return meta


# ---------------------------------------------------------------------------
# Russian localization for all user-visible strings. Internal rule keys stay in
# English so they can be matched against the LNDB GDL2 source file.
# ---------------------------------------------------------------------------
RU_STATUS = {
    "recommendation": "Рекомендация сформирована",
    "insufficient_data": "Недостаточно данных",
    "not_applicable": "Правило не применимо",
    "out_of_scope": "За пределами области применения",
    "no_confirmed_findings": "Подтверждённых находок нет",
}

RU_RECOMMENDATION = {
    "gt0002": "Рутинное наблюдение не требуется.",
    "gt0013": "Опционально КТ через 12 месяцев.",
    "gt0014": "КТ через 6–12 месяцев, затем рассмотреть КТ через 18–24 месяца.",
    "gt0017": "Рассмотреть КТ через 3 месяца, ПЭТ/КТ или забор ткани.",
    "gt0025": "КТ через 3–6 месяцев, затем рассмотреть КТ через 18–24 месяца.",
    "gt0026": "КТ через 3–6 месяцев, затем КТ через 18–24 месяца.",
    "gt0029": "Рутинное наблюдение не требуется.",
    "gt0031": "КТ через 6–12 месяцев для подтверждения персистенции, затем КТ каждые 2 года до 5 лет.",
    "gt0032": (
        "КТ через 3–6 месяцев для подтверждения персистенции. "
        "Если без изменений и солидный компонент <6 мм — ежегодная КТ в течение 5 лет."
    ),
    "gt0033": "КТ через 3–6 месяцев; при стабильности рассмотреть КТ через 2 и 4 года.",
    "gt0034": "КТ через 3–6 месяцев; дальнейшая тактика по наиболее подозрительному(ым) узлу(ам).",
}

RU_RULE_NAME = {
    "gt0002": "Солидный, одиночный или множественный, низкий риск, <6 мм",
    "gt0013": "Солидный, одиночный или множественный, высокий риск, <6 мм",
    "gt0014": "Солидный, одиночный, 6–8 мм, любой риск",
    "gt0017": "Солидный, одиночный, >8 мм, любой риск",
    "gt0025": "Солидные, множественные, низкий риск, 6–8 мм или >8 мм",
    "gt0026": "Солидные, множественные, высокий риск, 6–8 мм или >8 мм",
    "gt0029": "Субсолидный, одиночный, матовое стекло или частично солидный, <6 мм",
    "gt0031": "Субсолидный, одиночный, матовое стекло, ≥6 мм",
    "gt0032": "Субсолидный, одиночный, частично солидный, ≥6 мм",
    "gt0033": "Субсолидные, множественные, <6 мм",
    "gt0034": "Субсолидные, множественные, ≥6 мм",
}

RU_FIELD_LABEL = {
    "nodule_type": "Тип узелка",
    "nodule_count": "Число узелков",
    "size_mm": "Размер узелка, мм",
    "risk_level": "Уровень риска",
    "subsolid_features": "Признак субсолидного узелка",
    "subsolid_size_category": "Категория размера субсолидного узелка",
    "solid_size_category": "Категория размера солидного узелка",
    "age_years": "Возраст, лет",
    "known_primary_cancer": "Известная первичная опухоль",
    "immunocompromised": "Иммуносупрессия",
    "lung_cancer_screening": "Скрининг рака лёгкого",
    "nodule_count_code": "Число узелков (по карточкам)",
    "leading_candidate_id": "Ведущий (наиболее подозрительный) узелок",
    "physician_diameter_mm": "Диаметр, подтверждённый врачом (мм)",
    "solid_size_category": "Категория размера солидного узелка",
}

RU_FIELD_VALUE = {
    "solid": "Солидный",
    "subsolid": "Субсолидный",
    "single": "Одиночный",
    "multiple": "Множественные",
    "low": "Низкий",
    "high": "Высокий",
    "ground_glass": "Чистое матовое стекло",
    "part_solid": "Частично солидный",
    "lt6": "<6 мм",
    "6to8": "6–8 мм",
    "gt8": ">8 мм",
    "gte6": "≥6 мм",
    "unknown": "Не указано",
}


def format_input_value(key: str, value: Any) -> str:
    """Format one expert input value in Russian for display/report."""
    if value is None or value == "":
        return "Не указано"
    if isinstance(value, bool):
        return "Да" if value else "Нет"
    if isinstance(value, (int, float)):
        return f"{value:g}"
    return RU_FIELD_VALUE.get(str(value), str(value))


def localize_rule_result(result: RuleResult) -> dict[str, Any]:
    """Convert a RuleResult into a Russian-only display dictionary."""
    d = result.to_dict()
    d["status"] = RU_STATUS.get(result.status, result.status)
    d["raw_status"] = result.status
    d["conclusion_label"] = "Предварительный вывод" if result.preliminary else "Окончательный вывод"
    if result.rule_id in RU_RECOMMENDATION:
        d["recommendation"] = RU_RECOMMENDATION[result.rule_id]
    elif result.recommendation is not None:
        d["recommendation"] = "Рекомендация не сформирована."
    if result.rule_id in RU_RULE_NAME:
        d["rule_name"] = RU_RULE_NAME[result.rule_id]
    d["missing_fields"] = [RU_FIELD_LABEL.get(f, f) for f in result.missing_fields]
    d["missing_card_fields"] = [
        {
            "candidate_id": item["candidate_id"] or "Исследование",
            "field": CARD_FIELD_LABEL.get(item["field"], RU_FIELD_LABEL.get(item["field"], item["field"])),
        }
        for item in result.missing_card_fields
    ]
    d["applied_inputs"] = {
        RU_FIELD_LABEL.get(k, k): format_input_value(k, v)
        for k, v in result.applied_inputs.items()
    }
    d["study_inputs"] = {
        RU_FIELD_LABEL.get(k, k): format_input_value(k, v)
        for k, v in result.study_inputs.items()
    }
    d["confirmed_cards"] = [
        {
            "candidate_id": c["candidate_id"],
            "source": c.get("source", "Не указано"),
            "physician_diameter_mm": format_input_value("physician_diameter_mm", c.get("physician_diameter_mm")),
            "nodule_type": format_input_value("nodule_type", c.get("nodule_type")),
            "subsolid_features": format_input_value("subsolid_features", c.get("subsolid_features")),
            "size_category": c.get("size_category_label", "Не указано"),
        }
        for c in result.confirmed_cards
    ]
    return d


def localized_rules_table() -> list[dict[str, Any]]:
    """Russian description of the 11 supported GDL2 rules."""
    return [
        {
            "ID правила": rule["id"],
            "Условия": RU_RULE_NAME.get(rule["id"], rule["name"]),
            "Рекомендация": RU_RECOMMENDATION.get(rule["id"], ""),
        }
        for rule in RULES
    ]
