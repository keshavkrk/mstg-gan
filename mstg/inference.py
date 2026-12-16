"""Inference only needs a trusted generator checkpoint."""

from pathlib import Path

import cv2
import torch
from PIL import Image

from .crops import detect, square
from .data import ANGLES
from .loading import picture, tensor
from .models import MSTG
from .profiles import contract
from .runtime import read


def crop(im: Image.Image, size: int, box=None, prepared=False):
    if prepared:
        if im.width != im.height:
            raise ValueError("Prepared input must be a reviewed square crop")
        box = 0, 0, im.width
    if box is None:
        detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        box, _, reason = detect(im, detector)
        if not box:
            raise ValueError(f"{reason}. Supply a manual crop or a reviewed square.")
    return square(im, box, size)


class Predictor:
    def __init__(self, path: Path, device="cpu"):
        checkpoint = read(path)
        self.cfg = cfg = checkpoint["config"]
        self.phase = checkpoint["phase"]
        self.weights = checkpoint.get("weights")
        if checkpoint.get("kind", "production") != "production" or checkpoint.get(
            "contract", contract(cfg, self.phase)
        ) != contract(cfg, self.phase):
            raise ValueError("Expected compatible production checkpoint")
        self.manifest = checkpoint["manifest"]
        if self.phase == "estimator":
            raise ValueError("Select a generator checkpoint")
        self.device = device
        self.model = MSTG(cfg["model"], cfg["phases"][self.phase].get("condition", False))
        self.model.stg.load_state_dict(checkpoint["generator"])
        if self.model.estimator is not None:
            self.model.estimator.load_state_dict(checkpoint["estimator"])
        self.model.to(device).eval()

    @torch.inference_mode()
    def predict(self, im, angle, box=None, prepared=False):
        if angle not in ANGLES:
            raise ValueError("Choose a supported downward angle 0,15,...75")
        preview = crop(im, self.cfg["size"], box, prepared)
        x = tensor(preview)[None].to(self.device)
        outputs, d = self.model(x, angle // 15)
        stages = [picture(y[0]) for y in outputs]
        return (
            preview,
            stages,
            stages[-1] if stages else preview,
            None if d is None else d[0].tolist(),
        )
