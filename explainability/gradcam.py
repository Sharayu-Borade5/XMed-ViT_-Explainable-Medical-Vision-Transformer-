import torch
import numpy as np

def gradcam(feature_map, gradients):
    weights = gradients.mean(dim=(2, 3))
    cam = (weights[:, :, None, None] * feature_map).sum(1)
    cam = torch.relu(cam)
    cam /= cam.max()
    return cam
