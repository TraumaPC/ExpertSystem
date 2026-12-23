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

from dataclasses import dataclass, asdict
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
    status: str  # recommendation | insufficient_data | not_applicable | out_of_scope
    recommendation: str | None
    recommendation_group: str | None
    rule_id: str | None
    rule_name: str | None
    explanation: str
    applied_inputs: dict[str, Any]
    missing_fields: list[str]
    warnings: list[str]
    source: dict[str, Any]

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
    if v < 0:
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
    if result.rule_id in RU_RECOMMENDATION:
        d["recommendation"] = RU_RECOMMENDATION[result.rule_id]
    elif result.recommendation is not None:
        d["recommendation"] = "Рекомендация не сформирована."
    if result.rule_id in RU_RULE_NAME:
        d["rule_name"] = RU_RULE_NAME[result.rule_id]
    d["missing_fields"] = [RU_FIELD_LABEL.get(f, f) for f in result.missing_fields]
    d["applied_inputs"] = {
        RU_FIELD_LABEL.get(k, k): format_input_value(k, v)
        for k, v in result.applied_inputs.items()
    }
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
