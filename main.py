"""
Entry point for the micronodule-metastasis model.

Run (once implemented):
    python main.py --config config.yaml --task classification

Structure follows reference/MMNN_STS/main.py:
    1. load config
    2. build datasets (patient-level split)
    3. build model (CT encoder + temporal aggregation + fusion)
    4. train / evaluate (classification or survival)
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description="Micronodule metastasis prediction")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--task",
        choices=["classification", "survival"],
        default="classification",
        help="classification = binary progression; survival = time-to-progression",
    )
    parser.add_argument("--inference", action="store_true", help="evaluate only, do not train")
    args = parser.parse_args()

    # TODO: 1. load config.yaml          (utils/utils.py -> load_config)
    # TODO: 2. patient-level split       (utils/utils.py -> stratified_split)
    # TODO: 3. build datasets            (data/datasets.py)
    # TODO: 4. build model               (models/multimodal.py)
    # TODO: 5. train or evaluate         (losses/losses.py)
    raise NotImplementedError("Pipeline not implemented yet — fill in the TODOs above.")


if __name__ == "__main__":
    main()
