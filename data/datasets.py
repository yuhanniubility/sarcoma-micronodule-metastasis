"""
Datasets.

- ClinicalDataset : loads patient-level clinical csv and one-hot encodes categorical columns.
- NoduleROIDataset : loads per-nodule longitudinal ROI crops across timepoints (and nodule-level labels),
                     linked back to patient-level clinical records by patient UID (`MRN`).

See reference/MMNN_STS/data/ClinicalDatasets.py and ImageDatasets.py.
"""

from torch.utils.data import Dataset


class ClinicalDataset(Dataset):
    """Loads clinical variables, one row per patient.

    NOTE: label columns must be returned as float (e.g. `labels.float()`).
    The loss functions accept integer labels too, but casting explicitly in the
    dataset keeps batches consistent for the model and for metrics.
    """

    def __init__(self, csv_path, categorical_cols, numeric_cols, binary_cols):
        # TODO: read csv with pandas; one-hot encode categorical_cols;
        #       keep numeric_cols and binary_cols as-is; cast labels to float.
        raise NotImplementedError("TODO: implement ClinicalDataset")

    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, idx):
        raise NotImplementedError


class NoduleROIDataset(Dataset):
    """Loads nodule ROI crops for a patient across one or more timepoints."""

    def __init__(self, image_loc, roi_size_mm):
        # TODO: load a fixed-physical-size crop around each nodule at each timepoint.
        raise NotImplementedError("TODO: implement NoduleROIDataset")

    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, idx):
        raise NotImplementedError
