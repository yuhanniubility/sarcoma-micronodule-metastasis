# sarcoma-micronodule-metastasis

Multimodal longitudinal deep learning for nodule-level prediction of future lung metastasis in sarcoma patients.

## What this is

A project to build a deep learning model that, for each indeterminate pulmonary micronodule seen on a sarcoma patient's chest CT, predicts whether it will progress into a lung metastasis during follow-up.

## Status

Early stage — protocol drafting and feasibility assessment. The code is a scaffold: the model, loss, pipeline, and utility components are implemented, while the CT encoder, temporal aggregation, and datasets are still stubs.

## Quick start

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v     # run smoke tests (no patient data needed)
```

## Repository layout

```
.
├── config.yaml          # project configuration (paths, model choices, clinical variables)
├── main.py              # entry point (stub — train / evaluate)
├── LICENSE              # GPL-3.0
├── NOTICE               # license / attribution notice
├── requirements.txt     # dependencies
├── models/
│   ├── ct_encoder.py    # stub — per-timepoint CT nodule encoder
│   ├── temporal.py      # stub — time-aware aggregation for irregular serial CTs
│   ├── ct_pipeline.py   # adapter: encoder + temporal aggregation (exposes .backbone/.features)
│   ├── multimodal.py    # imaging + clinical fusion
│   └── mlp.py           # clinical tabular MLP
├── losses/
│   ├── losses.py        # focal BCE, multilabel BCE, Cox
│   └── gradient_blender.py  # gradient blending for multimodal training
├── data/
│   ├── constants.py     # clinical variable lists
│   └── datasets.py      # stub — clinical + nodule ROI datasets
├── utils/
│   └── utils.py         # stratified patient-level split, config loader, model saving, feature extractor
└── tests/
    └── test_smoke.py    # smoke tests for the reusable components
```

## Data contract (for the model input)

```python
x = {
    "image": {
        "crops": torch.Tensor,        # (B, T, C, D, H, W) — nodule crops per timepoint
        "time_deltas": torch.Tensor,  # (B, T) — days from baseline per timepoint
        "mask": torch.Tensor,         # optional (B, T) — 1/True for real scans, 0/False for padding
    },
    "clinical": torch.Tensor,         # (B, num_encoded_clinical_features)
}
# output: (B, num_outputs)  — num_outputs = 1 for binary (sigmoid + focal)
```

## License

This project is licensed under the GPL-3.0; see `LICENSE` and `NOTICE` for details. Portions are adapted from [DigITs-AIML/MMNN_STS](https://github.com/DigITs-AIML/MMNN_STS), which is also licensed under GPL-3.0.

## Note

- No patient data is stored in this repository (see `.gitignore`).
- The internal data-inventory sheet is kept outside this repository.
- Public repository — work in progress.
