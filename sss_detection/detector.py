from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from skimage import measure, morphology

from .config import DetectorConfig


@dataclass
class Detection:
    bbox: tuple
    centroid: tuple
    area: float
    confidence: float
    class_name: str
    mask: np.ndarray = None
    features: dict = None

    def __post_init__(self):
        if self.features is None:
            self.features = {}


class SonarDetector:

    def __init__(self, config):
        self.config = config

    def detect(self, image):
        if self.config.method == "cfar_shadow":
            return _detect_cfar_shadow(image, self.config)
        elif self.config.method == "morphology":
            return _detect_morphology(image, self.config)
        elif self.config.method == "deep_learning":
            return _detect_dl(image, self.config)
        else:
            raise ValueError(f"未知检测方法: {self.config.method}")


# CFAR + 阴影分析

def _detect_cfar_shadow(image, config):
    h, w = image.shape

    shadow_thresh = np.percentile(image, config.shadow_threshold_percentile)
    shadow_bin = (image <= shadow_thresh).astype(np.uint8)
    shadow_bin = cv2.morphologyEx(shadow_bin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    shadow_bin = cv2.morphologyEx(shadow_bin, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    highlight_thresh = np.percentile(image, config.highlight_threshold_percentile)
    highlight_bin = (image >= highlight_thresh).astype(np.uint8)
    highlight_bin = cv2.morphologyEx(highlight_bin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    shadows = _extract_regions(shadow_bin, min_area=config.min_shadow_area, label="shadow")
    highlights = _extract_regions(highlight_bin, min_area=config.min_highlight_area, label="highlight")

    detections = _pair_highlights_shadows(shadows, highlights, config, image)
    detections.extend(_extract_standalone_shadows(shadows, config))
    detections.extend(_extract_standalone_highlights(highlights, config))

    return detections


def _extract_regions(binary, min_area, label):
    labeled, num = ndimage.label(binary)
    regions = []
    for i in range(1, num + 1):
        mask = (labeled == i).astype(np.uint8)
        area = np.sum(mask)
        if area < min_area:
            continue
        props = measure.regionprops(mask.astype(int))
        if not props:
            continue
        p = props[0]
        y, x = p.centroid
        y1, x1, y2, x2 = p.bbox
        regions.append(Detection(
            bbox=(x1, y1, x2 - x1, y2 - y1),
            centroid=(x, y),
            area=float(area),
            confidence=0.0,
            class_name=label,
            mask=mask,
            features={
                "eccentricity": p.eccentricity,
                "solidity": p.solidity,
                "extent": p.extent,
                "major_axis_length": p.axis_major_length,
                "minor_axis_length": p.axis_minor_length,
                "orientation": p.orientation,
            },
        ))
    return regions


def _pair_highlights_shadows(shadows, highlights, config, image):
    paired = []
    used_hl = set()

    for si, sh in enumerate(shadows):
        scx, scy = sh.centroid
        best_dist = config.candidate_pair_distance_max
        best_hl = -1

        for hi, hl in enumerate(highlights):
            if hi in used_hl:
                continue
            hcx, hcy = hl.centroid
            # 阴影应该在高亮的远侧
            if scy <= hcy:
                continue
            dist = np.sqrt((scx - hcx) ** 2 + (scy - hcy) ** 2)
            if dist < best_dist:
                vertical_dist = scy - hcy
                if 0 < vertical_dist < config.candidate_pair_distance_max:
                    best_dist = dist
                    best_hl = hi

        if best_hl >= 0:
            hl = highlights[best_hl]
            used_hl.add(best_hl)

            x1 = min(sh.bbox[0], hl.bbox[0])
            y1 = min(sh.bbox[1], hl.bbox[1])
            x2 = max(sh.bbox[0] + sh.bbox[2], hl.bbox[0] + hl.bbox[2])
            y2 = max(sh.bbox[1] + sh.bbox[3], hl.bbox[1] + hl.bbox[3])

            shadow_val = np.mean(image[sh.bbox[1]:sh.bbox[1]+sh.bbox[3],
                                         sh.bbox[0]:sh.bbox[0]+sh.bbox[2]])
            hl_val = np.mean(image[hl.bbox[1]:hl.bbox[1]+hl.bbox[3],
                                    hl.bbox[0]:hl.bbox[0]+hl.bbox[2]])
            contrast = hl_val - shadow_val

            paired.append(Detection(
                bbox=(x1, y1, x2 - x1, y2 - y1),
                centroid=((sh.centroid[0] + hl.centroid[0]) / 2,
                          (sh.centroid[1] + hl.centroid[1]) / 2),
                area=sh.area + hl.area,
                confidence=min(contrast / (hl_val + 1e-6), 1.0),
                class_name="paired_object",
                features={
                    "shadow_area": sh.area,
                    "highlight_area": hl.area,
                    "shadow_elongation": sh.features.get("eccentricity", 0),
                    "contrast": contrast,
                },
            ))

    return paired


def _extract_standalone_shadows(shadows, config):
    out = []
    for sh in shadows:
        elong = sh.features.get("eccentricity", 0)
        if elong > 0.7:
            sh.confidence = 0.3
            sh.class_name = "possible_buried"
            out.append(sh)
    return out


def _extract_standalone_highlights(highlights, config):
    out = []
    for hl in highlights:
        solidity = hl.features.get("solidity", 1.0)
        if solidity > 0.8:
            hl.confidence = 0.2
            hl.class_name = "highlight_only"
            out.append(hl)
    return out


# 形态学滤波

def _detect_morphology(image, config):
    img_u8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, config.morph_open_kernel)
    tophat = cv2.morphologyEx(img_u8, cv2.MORPH_TOPHAT, kernel_open)

    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, config.morph_close_kernel)
    blackhat = cv2.morphologyEx(img_u8, cv2.MORPH_BLACKHAT, kernel_close)

    th_hl = np.percentile(tophat, 95)
    th_sh = np.percentile(blackhat, 95)
    hl_bin = (tophat > th_hl).astype(np.uint8)
    sh_bin = (blackhat > th_sh).astype(np.uint8)

    detections = _extract_regions(hl_bin, config.min_highlight_area, "highlight")
    detections += _extract_regions(sh_bin, config.min_shadow_area, "shadow")
    return detections


# 深度学习

def _detect_dl(image, config):
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError("需要 pip install ultralytics")

    if not config.model_path:
        raise ValueError("config.model_path 未设置")

    model = YOLO(config.model_path)
    img_vis = _sonar_to_visual(image)

    results = model(img_vis, conf=config.confidence_threshold, iou=config.nms_iou_threshold)

    detections = []
    for r in results:
        boxes = r.boxes
        if boxes is None:
            continue
        for box in boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = r.names.get(cls_id, f"class_{cls_id}")
            x1, y1, x2, y2 = map(int, xyxy)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            detections.append(Detection(
                bbox=(x1, y1, x2 - x1, y2 - y1),
                centroid=(cx, cy),
                area=(x2 - x1) * (y2 - y1),
                confidence=conf,
                class_name=cls_name,
            ))
    return detections


def _sonar_to_visual(image):
    img_norm = np.clip(image, 0, 1)
    img_u8 = (img_norm * 255).astype(np.uint8)
    colored = cv2.applyColorMap(img_u8, cv2.COLORMAP_BONE)
    return colored
