"""Clinical label harmonisation for post-selection endpoint evaluation."""
import pandas as pd

def normalize_clinical(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["patient_id"] = frame.patient_id.astype(str).str.strip()
    frame["Clinical_Stage"] = frame.Clinical_Stage.replace({"I/II": "CS I/II"})
    frame["Treatment_Group"] = frame.Treatment_Group.replace({
        "Palliative therapy": "Palliative therapy",
        "Pre-operative therapy": "Pre-operative/definitive therapy",
        "Definitive Chemo/radiation": "Pre-operative/definitive therapy",
        "Direct to Surgery": "Other therapy",
        "Others": "Other therapy",
        "EMR then surgery": "Other therapy",
    })
    return frame
