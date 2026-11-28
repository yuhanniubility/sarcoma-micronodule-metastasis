"""
Shared constants.

Clinical variable lists adapted from DigITs-AIML/MMNN_STS data/constants.py (GPL-3.0),
with the targets changed to this project's micronodule-progression endpoint and a few
typos cleaned (e.g. the unmatched parenthesis in 'RT Type').
"""

# ---- clinical predictors (same variables as MMNN_STS PRE_OP_PREDICTORS) ----
CATEGORICAL_COLS = [
    "Sex",
    "Location3",
    "Diagnosis",
    "Chemo (Neoadjuvant)",
    "RT Type",  # 0 = preop, 1 = postop
]

NUMERIC_COLS = [
    "Age",
    "TumorSize",
    "TumorVolume (cm^3)",
    "TumorGrade",
]

BINARY_COLS = [
    "TumorDepth",  # 1 = deep to fascia, 0 = superficial
    "Metsatpresentation",
]

CLINICAL_PREDICTORS = CATEGORICAL_COLS + NUMERIC_COLS + BINARY_COLS

# ---- targets (changed for this project) ----
TARGET_BINARY = "progression"          # Candidate Label A (primary): progressed to metastasis within horizon
TARGET_BASELINE = "metastasis_now"     # Candidate Label B (optional): already metastasis at baseline CT
TARGET_TIME = "time_to_progression"    # days from baseline to event or censoring

NUM_CLASSES = 2          # number of possible labels (no-progression / progression)
NUM_OUTPUTS = 1          # network output size for binary task (1 logit -> sigmoid)
CLASS_NAMES = ["no_progression", "progression"]
