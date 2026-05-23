"""异物分类模块。

将检测到的目标分类到具体类别：水雷(Mine)、沉船(Wreck)、管线(Pipe)等。
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from .config import ClassifierConfig
from .detector import Detection


class ObjectClassifier:
    """异物分类器。"""

    def __init__(self, config: ClassifierConfig, pixel_resolution: float = 0.05):
        self.config = config
        self.pixel_resolution = pixel_resolution  # m/px

    def classify(self, detections: List[Detection]) -> List[Detection]:
        """对检测结果进行分类。"""
        if self.config.method == "rule_based":
            return self._rule_based(detections)
        elif self.config.method == "svm":
            return self._svm_classify(detections)
        elif self.config.method == "cnn":
            return self._cnn_classify(detections)
        return detections

    # ------------------------------------------------------------------
    def _rule_based(self, detections: List[Detection]) -> List[Detection]:
        """基于几何/声学特征的规则分类。

        分类逻辑 (侧扫声纳中的目标特征):
          - Mine-like: 小尺寸、高亮-阴影配对清晰、阴影长宽比大
          - Wreck-like: 大尺寸、不规则形状、高亮区大
          - Pipe/Cable: 细长线性目标、沿特定方向延伸
          - Rock/Boulder: 高亮、无规则形状、阴影短
          - Unknown: 不满足上述条件
        """
        for det in detections:
            f = det.features
            w_m = det.bbox[2] * self.pixel_resolution  # 宽度 (米)
            h_m = det.bbox[3] * self.pixel_resolution  # 高度 (米)

            hl_area_m2 = f.get("highlight_area", 0) * self.pixel_resolution**2
            sh_area_m2 = f.get("shadow_area", 0) * self.pixel_resolution**2
            elong = f.get("shadow_elongation", 0)
            contrast = f.get("contrast", 0)

            # ---------- 水雷类 ----------
            if (
                det.class_name == "paired_object"
                and w_m <= self.config.mine_like_max_dims[0]
                and h_m <= self.config.mine_like_max_dims[1]
                and elong > 0.6
            ):
                det.class_name = "mine_like"
                det.confidence = min(det.confidence * 1.2, 1.0)

            # ---------- 沉船类 ----------
            elif (
                w_m > self.config.wreck_like_min_dims[0]
                or h_m > self.config.wreck_like_min_dims[1]
            ) and hl_area_m2 > 2.0:
                det.class_name = "wreck_like"
                det.confidence *= 0.8

            # ---------- 管线/电缆 ----------
            elif elong > 0.9 and hl_area_m2 > 0.5 and hl_area_m2 < 10.0:
                orientation = f.get("orientation", 0)
                det.class_name = "pipe_like"
                det.features["orientation_deg"] = np.degrees(orientation)
                det.confidence *= 0.7

            # ---------- 礁石/石块 ----------
            elif det.class_name == "highlight_only" and elong < 0.5:
                det.class_name = "rock_like"
                det.confidence *= 0.5

            # ---------- 掩埋物 ----------
            elif det.class_name == "possible_buried":
                det.class_name = "buried_object"
                det.confidence *= 0.6

            # ---------- 默认 ----------
            else:
                if det.class_name in ("unknown", "paired_object"):
                    det.class_name = "unknown_object"

        return detections

    # ------------------------------------------------------------------
    def _svm_classify(self, detections: List[Detection]) -> List[Detection]:
        """使用预训练的 SVM 分类器。"""
        if not self.config.svm_model_path:
            raise ValueError("SVM 模型路径未设置")

        import joblib
        model = joblib.load(self.config.svm_model_path)

        for det in detections:
            feature_vec = _extract_feature_vector(det)
            if feature_vec is not None:
                pred = model.predict([feature_vec])[0]
                proba = model.predict_proba([feature_vec])[0]
                det.class_name = str(pred)
                det.confidence = float(np.max(proba))

        return detections

    # ------------------------------------------------------------------
    def _cnn_classify(self, detections: List[Detection]) -> List[Detection]:
        """使用 CNN 分类器（裁剪目标区域后推理）。"""
        raise NotImplementedError("CNN 分类器需要提供裁剪后的图像 patch")


def _extract_feature_vector(det: Detection) -> Optional[List[float]]:
    """从 Detection 中提取特征向量。"""
    f = det.features
    keys = [
        "area", "eccentricity", "solidity", "extent",
        "major_axis_length", "minor_axis_length",
        "shadow_area", "highlight_area", "shadow_elongation", "contrast",
    ]
    vec = [f.get(k, 0.0) for k in keys]
    # 处理 None / NaN
    vec = [v if v is not None and np.isfinite(v) else 0.0 for v in vec]
    return vec
