import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import PipelineConfig
from .loader import load_sss_data
from .preprocessing import preprocess
from .detector import SonarDetector, Detection
from .classifier import ObjectClassifier
from .visualize import create_report, show_detections


class SSSDetectionPipeline:

    def __init__(self, config=None):
        self.config = config or PipelineConfig()
        self.detector = SonarDetector(self.config.detector)
        self.classifier = ObjectClassifier(
            self.config.classifier,
            pixel_resolution=self.config.pixel_resolution,
        )

    def run_file(self, filepath, visualize=True, output_report=True):
        if self.config.verbose:
            print(f"[加载] {filepath}")

        data = load_sss_data(filepath)
        return self.run(data.image, output_filename=Path(filepath).stem,
                        visualize=visualize, output_report=output_report)

    def run(self, image, output_filename="result", visualize=True, output_report=True):
        if self.config.verbose:
            print("[预处理] 去噪 / TVG / 斜距校正 ...")
        img_processed = preprocess(image, self.config.preprocess)

        if self.config.verbose:
            print(f"[检测] 方法: {self.config.detector.method}")
        detections = self.detector.detect(img_processed)

        if self.config.verbose:
            print(f"  -> 检测到 {len(detections)} 个候选目标")

        if self.config.verbose:
            print(f"[分类] 方法: {self.config.classifier.method}")
        detections = self.classifier.classify(detections)

        cls_counts = {}
        for d in detections:
            cls_counts[d.class_name] = cls_counts.get(d.class_name, 0) + 1
        if self.config.verbose:
            print("  分类结果:")
            for cls, cnt in sorted(cls_counts.items()):
                print(f"    {cls}: {cnt}")

        if visualize and not output_report:
            show_detections(img_processed, detections)

        if output_report:
            out_path = str(Path(self.config.output_dir) / f"{output_filename}_report.png")
            create_report(img_processed, detections, out_path)
            if self.config.verbose:
                print(f"[报告] 已保存到 {out_path}")

        json_path = str(Path(self.config.output_dir) / f"{output_filename}_detections.json")
        self._save_json(detections, json_path)

        return detections

    def run_batch(self, file_pattern, visualize=False):
        from glob import glob
        files = sorted(glob(file_pattern))
        if not files:
            print(f"未找到匹配文件: {file_pattern}")
            return {}

        results = {}
        for fp in files:
            dets = self.run_file(fp, visualize=visualize, output_report=True)
            results[fp] = dets
        return results

    def _save_json(self, detections, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {
            "timestamp": datetime.now().isoformat(),
            "num_detections": len(detections),
            "detections": [],
        }
        for det in detections:
            item = {
                "bbox": list(det.bbox),
                "centroid": list(det.centroid),
                "area": det.area,
                "confidence": det.confidence,
                "class_name": det.class_name,
                "features": {
                    k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v))
                    for k, v in det.features.items()
                },
            }
            data["detections"].append(item)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        if self.config.verbose:
            print(f"[JSON] 检测结果已保存到 {path}")
