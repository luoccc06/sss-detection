import numpy as np

from .config import ClassifierConfig
from .detector import Detection


class ObjectClassifier:

    def __init__(self, config, pixel_resolution=0.05):
        self.config = config
        self.pixel_resolution = pixel_resolution

    def classify(self, detections):
        if self.config.method == "rule_based":
            return self._rule_based(detections)
        elif self.config.method == "svm":
            return self._svm_classify(detections)
        elif self.config.method == "cnn":
            return self._cnn_classify(detections)
        return detections

    def _rule_based(self, detections):
        for det in detections:
            f = det.features
            w_m = det.bbox[2] * self.pixel_resolution
            h_m = det.bbox[3] * self.pixel_resolution

            hl_area_m2 = f.get("highlight_area", 0) * self.pixel_resolution ** 2
            elong = f.get("shadow_elongation", 0)
            contrast = f.get("contrast", 0)

            if (
                det.class_name == "paired_object"
                and w_m <= self.config.mine_like_max_dims[0]
                and h_m <= self.config.mine_like_max_dims[1]
                and elong > 0.6
            ):
                det.class_name = "mine_like"
                det.confidence = min(det.confidence * 1.2, 1.0)

            elif (
                w_m > self.config.wreck_like_min_dims[0]
                or h_m > self.config.wreck_like_min_dims[1]
            ) and hl_area_m2 > 2.0:
                det.class_name = "wreck_like"
                det.confidence *= 0.8

            elif elong > 0.9 and hl_area_m2 > 0.5 and hl_area_m2 < 10.0:
                orientation = f.get("orientation", 0)
                det.class_name = "pipe_like"
                det.features["orientation_deg"] = np.degrees(orientation)
                det.confidence *= 0.7

            elif det.class_name == "highlight_only" and elong < 0.5:
                det.class_name = "rock_like"
                det.confidence *= 0.5

            elif det.class_name == "possible_buried":
                det.class_name = "buried_object"
                det.confidence *= 0.6

            else:
                if det.class_name in ("unknown", "paired_object"):
                    det.class_name = "unknown_object"

        return detections

    def _svm_classify(self, detections):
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

    def _cnn_classify(self, detections):
        raise NotImplementedError("CNN 分类器需要提供裁剪后的图像 patch")


def _extract_feature_vector(det):
    f = det.features
    keys = [
        "area", "eccentricity", "solidity", "extent",
        "major_axis_length", "minor_axis_length",
        "shadow_area", "highlight_area", "shadow_elongation", "contrast",
    ]
    vec = [f.get(k, 0.0) for k in keys]
    vec = [v if v is not None and np.isfinite(v) else 0.0 for v in vec]
    return vec
