"""
Per-timepoint chest CT nodule encoder.

Takes a nodule ROI crop (fixed physical size, e.g. 48x48x48 mm) and returns a
fixed-length feature vector for that timepoint.

Two options (see config.yaml -> ImageModel.encoder):
  1. foundation_model : a pretrained 3D chest CT foundation model
     (e.g. TANGERINE / UCLIF / Merlin), frozen or LoRA-fine-tuned.
     -> label-efficient, best for small datasets.
  2. densenet3d / resnet3d : a 3D CNN fallback, analogous to the image encoders
     in reference/MMNN_STS/models/densenet.py and resnet.py, but for CT.

TODO: pick a concrete backbone and implement the forward pass.
"""

import torch.nn as nn


class CTNoduleEncoder(nn.Module):
    def __init__(self, num_features: int, backbone: str = "foundation_model"):
        super().__init__()
        self.backbone_name = backbone
        self.num_features = num_features
        # TODO: instantiate the actual backbone, then add a projection head
        #       that maps backbone output -> num_features.

    def forward(self, x):
        # x: (B, 1, D, H, W) — a batch of nodule ROI crops
        raise NotImplementedError("TODO: implement the CT encoder forward pass")
