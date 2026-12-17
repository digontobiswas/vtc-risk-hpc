"""Segmentation and depth models for the CPU re-run.

Differences from the original GPU code (models/segmentation_model.py, models/depth_model.py):
  * segmentation uses YOLO26-seg instance MASKS, not filled bounding boxes;
  * depth is returned RAW (not divided by the per-frame maximum), so the
    normalisation can be chosen later in evaluate_cache.py.
"""
import cv2
import numpy as np
import torch


class MaskSegmenter:
    """YOLO26-seg -> (H, W) uint8 map of class ids (COCO id + 1, 0 = background)."""

    def __init__(self, weights, conf=0.25):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf = conf

    def __call__(self, rgb):
        h, w = rgb.shape[:2]
        seg = np.zeros((h, w), np.uint8)
        res = self.model(rgb, conf=self.conf, retina_masks=True, device="cpu", verbose=False)[0]
        if res.masks is None or res.boxes is None or len(res.boxes) == 0:
            return seg
        masks = res.masks.data.cpu().numpy() > 0.5            # (N, H, W) at frame size
        cls = res.boxes.cls.cpu().numpy().astype(np.int64) + 1
        conf = res.boxes.conf.cpu().numpy()
        for i in np.argsort(conf):                            # most confident painted last
            m = masks[i]
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            seg[m] = cls[i]
        return seg


class RawDepth:
    """Depth Anything 3 -> (H, W) float32 raw depth at frame size (larger = farther)."""

    def __init__(self, weights_dir):
        from depth_anything_3.api import DepthAnything3
        self.model = DepthAnything3.from_pretrained(weights_dir).to(torch.device("cpu")).eval()

    def __call__(self, rgb):
        h, w = rgb.shape[:2]
        with torch.inference_mode():
            pred = self.model.inference([rgb])
        d = np.asarray(pred.depth, dtype=np.float32).squeeze()
        return cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
