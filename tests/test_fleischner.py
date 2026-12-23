"""Unit tests for Fleischner LNDB v1 rule implementation."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.fleischner import evaluate_fleischner


def main():
    # 18 fixture-like cases from LNDB test yml.
    cases = [
        ({"nodule_type":"solid","nodule_count":"single","risk_level":"low","size_mm":9.0}, "gt0017"),
        ({"nodule_type":"solid","nodule_count":"single","risk_level":"low","size_mm":7.0}, "gt0014"),
        ({"nodule_type":"solid","nodule_count":"single","risk_level":"low","size_mm":5.0}, "gt0002"),
        ({"nodule_type":"solid","nodule_count":"single","risk_level":"high","size_mm":5.0}, "gt0013"),
        ({"nodule_type":"solid","nodule_count":"single","risk_level":"high","size_mm":7.0}, "gt0014"),
        ({"nodule_type":"solid","nodule_count":"single","risk_level":"high","size_mm":9.0}, "gt0017"),
        ({"nodule_type":"solid","nodule_count":"multiple","risk_level":"low","size_mm":9.0}, "gt0025"),
        ({"nodule_type":"solid","nodule_count":"multiple","risk_level":"low","size_mm":7.0}, "gt0025"),
        ({"nodule_type":"solid","nodule_count":"multiple","risk_level":"low","size_mm":5.0}, "gt0002"),
        ({"nodule_type":"solid","nodule_count":"multiple","risk_level":"high","size_mm":9.0}, "gt0026"),
        ({"nodule_type":"solid","nodule_count":"multiple","risk_level":"high","size_mm":7.0}, "gt0026"),
        ({"nodule_type":"solid","nodule_count":"multiple","risk_level":"high","size_mm":5.0}, "gt0013"),
        ({"nodule_type":"subsolid","nodule_count":"single","subsolid_features":"part_solid","size_mm":6.0}, "gt0032"),
        ({"nodule_type":"subsolid","nodule_count":"single","subsolid_features":"part_solid","size_mm":5.0}, "gt0029"),
        ({"nodule_type":"subsolid","nodule_count":"single","subsolid_features":"ground_glass","size_mm":5.0}, "gt0029"),
        ({"nodule_type":"subsolid","nodule_count":"single","subsolid_features":"ground_glass","size_mm":6.0}, "gt0031"),
        ({"nodule_type":"subsolid","nodule_count":"multiple","size_mm":6.0}, "gt0034"),
        ({"nodule_type":"subsolid","nodule_count":"multiple","size_mm":5.0}, "gt0033"),
    ]

    failures = []
    for inp, expected_rule in cases:
        res = evaluate_fleischner(inp)
        if res.rule_id != expected_rule or res.status != "recommendation":
            failures.append((inp, expected_rule, res.status, res.rule_id, res.explanation))

    # Boundary / sanity checks
    boundary = [
        ({"nodule_type":"solid","nodule_count":"single","risk_level":"low","size_mm":5.99}, "gt0002"),
        ({"nodule_type":"solid","nodule_count":"single","risk_level":"low","size_mm":6.0}, "gt0014"),
        ({"nodule_type":"solid","nodule_count":"single","risk_level":"low","size_mm":8.0}, "gt0014"),
        ({"nodule_type":"solid","nodule_count":"single","risk_level":"low","size_mm":8.01}, "gt0017"),
        ({"nodule_type":"subsolid","nodule_count":"single","subsolid_features":"ground_glass","size_mm":5.99}, "gt0029"),
        ({"nodule_type":"subsolid","nodule_count":"single","subsolid_features":"ground_glass","size_mm":6.0}, "gt0031"),
    ]
    for inp, expected_rule in boundary:
        res = evaluate_fleischner(inp)
        if res.rule_id != expected_rule:
            failures.append((inp, expected_rule, res.status, res.rule_id, res.explanation))

    # Missing / out of scope
    missing = evaluate_fleischner({"nodule_type":"solid","nodule_count":"single","size_mm":7.0})
    if missing.status != "insufficient_data":
        failures.append(("missing risk", "insufficient_data", missing.status, missing.missing_fields))

    young = evaluate_fleischner({"nodule_type":"solid","nodule_count":"single","risk_level":"low","size_mm":5.0,"age_years":20})
    if young.status != "out_of_scope":
        failures.append(("young", "out_of_scope", young.status))

    screening = evaluate_fleischner({"nodule_type":"solid","nodule_count":"single","risk_level":"low","size_mm":5.0,"lung_cancer_screening":True})
    if screening.status != "out_of_scope":
        failures.append(("screening", "out_of_scope", screening.status))

    # unsupported combo
    unsupported = evaluate_fleischner({"nodule_type":"subsolid","nodule_count":"multiple","subsolid_features":"ground_glass","size_mm":7.0})
    # This is covered by gt0034 (multiple >=6mm) in LNDB v1 regardless of feature; so should recommend.
    if unsupported.rule_id != "gt0034":
        failures.append(("multiple subsolid feature ignored by rule", "gt0034", unsupported.rule_id))

    print("cases:", len(cases) + len(boundary))
    print("failures:", len(failures))
    for f in failures:
        print("FAIL:", f)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
