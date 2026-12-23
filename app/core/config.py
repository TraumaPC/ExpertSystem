"""Core configuration for ExpertSystem."""
from __future__ import annotations

from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]          # .../ExpertSystem/app
PROJECT_ROOT = APP_DIR.parent                           # .../ExpertSystem
WORKSPACE_ROOT = PROJECT_ROOT.parent                    # .../Diplom

DEEPLUNG_ROOT = WORKSPACE_ROOT / "DeepLung"
DEEPLUNG_CONFIG = DEEPLUNG_ROOT / "configs" / "luna16_dpn26.json"
DEEPLUNG_CHECKPOINT = DEEPLUNG_ROOT / "experiments" / "deeplung_dpn26" / "holdout" / "last.pt"
DEEPLUNG_PREPROCESSED_DIR = DEEPLUNG_ROOT / "data" / "preprocessed"
DEEPLUNG_SMOKE_PREPROCESSED_DIR = DEEPLUNG_ROOT / "data" / "preprocessed_smoke"
LUNA_SEGMENTATION_DIR = WORKSPACE_ROOT / "luna" / "seg-lungs-LUNA16"

# Default lung display window (HU): DeepLung uses [-1200, 600] -> level -600, width 1800.
DEFAULT_LUNG_WINDOW_LEVEL = -600.0
DEFAULT_LUNG_WINDOW_WIDTH = 1800.0

FLEISCHNER_GDL2 = (
    WORKSPACE_ROOT
    / "Diplom reference"
    / "LNDB"
    / "guidelines"
    / "Fleischner_Society_Guidelines_for_Incidental_Pulmonary_Nodules.v1.gdl2.json"
)
FLEISCHNER_ARCHETYPE = (
    WORKSPACE_ROOT
    / "Diplom reference"
    / "LNDB"
    / "archetypes"
    / "openEHR-EHR-OBSERVATION.fleischner_society_guidelines_for_incidental_pulmonary_nodules.v0.adl"
)
FLEISCHNER_TEST = (
    WORKSPACE_ROOT
    / "Diplom reference"
    / "LNDB"
    / "guidelines"
    / "Fleischner_Society_Guidelines_for_Incidental_Pulmonary_Nodules.v1.test.yml"
)

# Default inference settings mirror DeepLung config but allow UI overrides.
DEFAULT_INFERENCE = {
    "side_len": 144,
    "margin": 32,
    "det_thresh": -1.5,
    "nms_threshold": 0.1,
    "min_diameter": 3.0,
    "max_candidates": 20,
    "batch_size": 1,
    "amp": True,
}

DISCLAIMER = (
    "Исследовательский прототип. Результат не является медицинским диагнозом "
    "и предназначен только для проверки врачом."
)
