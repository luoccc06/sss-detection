"""端到端侧扫声纳异物识别流水线。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np

from .config import PipelineConfig
from .loader import load_sss_data, SSSData
from .preprocessing import preprocess
from .detector import SonarDetector, Detection
from .classifier import ObjectClassifier
from .visualize import create_report, show_detections


class SSSDetectionPipeline:
    """侧扫声纳异物识别完整流水线。"""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.detector = SonarDetector(self.config.detector)
        self.classifier = ObjectClassifier(
            self.config.classifier,
            pixel_resolution=self.config.pixel_resolution,
        )

    def run_file(
        self,
        filepath: str,
        visualize: bool = True,
        output_report: bool = True,
    ) -> List[Detection]:
        """处理单个声纳文件。

        Parameters
        ----------
        filepath: 声纳数据文件路径
        visualize: 是否弹出可视化窗口
        output_report: 是否保存报告图像

        Returns
        -------
        检测结果列表
        """
        if self.config.verbose:
            print(f"[加载] {filepath}")

        data = load_sss_data(filepath)
        return self.run(data.image, output_filename=Path(filepath).stem,
                        visualize=visualize, output_report=output_report)

    def run(
        self,
        image: np.ndarray,
        output_filename: str = "result",
        visualize: bool = True,
        output_report: bool = True,
    ) -> List[Detection]:
        """对声纳图像执行完整检测流水线。

        Parameters
        ----------
        image: 声纳图像 (H, W), float32
        output_filename: 输出文件基础名
        visualize: 是否弹出可视化窗口
        output_report: 是否保存报告

        Returns
        -------
        检测结果列表
        """
        # ---- 1. 预处理 ----
        if self.config.verbose:
            print("[预处理] 去噪 / TVG / 斜距校正 ...")
        img_processed = preprocess(image, self.config.preprocess)

        # ---- 2. 目标检测 ----
        if self.config.verbose:
            print(f"[检测] 方法: {self.config.detector.method}")
        detections = self.detector.detect(img_processed)

        if self.config.verbose:
            print(f"  -> 检测到 {len(detections)} 个候选目标")

        # ---- 3. 分类 ----
        if self.config.verbose:
            print(f"[分类] 方法: {self.config.classifier.method}")
        detections = self.classifier.classify(detections)

        # 按类别统计
        cls_counts = {}
        for d in detections:
            cls_counts[d.class_name] = cls_counts.get(d.class_name, 0) + 1
        if self.config.verbose:
            print("  分类结果:")
            for cls, cnt in sorted(cls_counts.items()):
                print(f"    {cls}: {cnt}")

        # ---- 4. 可视化 ----
        if visualize:
            if not output_report:  # 避免重复显示
                show_detections(img_processed, detections)

        if output_report:
            out_path = str(Path(self.config.output_dir) / f"{output_filename}_report.png")
            create_report(img_processed, detections, out_path)
            if self.config.verbose:
                print(f"[报告] 已保存到 {out_path}")

        # ---- 5. 保存 JSON 结果 ----
        json_path = str(Path(self.config.output_dir) / f"{output_filename}_detections.json")
        self._save_json(detections, json_path)

        return detections

    def run_batch(
        self,
        file_pattern: str,
        visualize: bool = False,
    ) -> dict:
        """批量处理多个文件。

        Parameters
        ----------
        file_pattern: 文件 glob 模式，如 "data/*.png"
        visualize: 是否逐一显示
        """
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

    # ------------------------------------------------------------------
    def _save_json(self, detections: List[Detection], path: str):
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
