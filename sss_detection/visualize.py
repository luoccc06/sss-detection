"""可视化模块 —— 检测结果叠加、瀑布图显示、报告生成。"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .detector import Detection

# 类别颜色映射
_CLASS_COLORS = {
    "mine_like":       (0, 0, 255),     # 红色
    "wreck_like":      (255, 0, 0),     # 蓝色
    "pipe_like":       (0, 255, 255),   # 黄色
    "rock_like":       (128, 128, 128), # 灰色
    "buried_object":   (255, 0, 255),   # 品红
    "paired_object":   (0, 255, 0),     # 绿色
    "shadow":          (0, 128, 128),   # 暗青色
    "highlight":       (128, 0, 128),   # 紫色
    "highlight_only":  (200, 200, 0),   # 暗黄
    "possible_buried": (128, 128, 0),   # 橄榄
    "unknown_object":  (255, 255, 255), # 白色
}


def draw_detections(
    image: np.ndarray,
    detections: List[Detection],
    show_labels: bool = True,
    show_confidence: bool = True,
    line_thickness: int = 2,
    font_scale: float = 0.5,
) -> np.ndarray:
    """在声纳图像上绘制检测框和标签。

    返回 BGR 彩色图像。
    """
    # 转为 3 通道
    if image.ndim == 2:
        disp = cv2.cvtColor((np.clip(image, 0, 1) * 255).astype(np.uint8),
                            cv2.COLOR_GRAY2BGR)
    else:
        disp = image.copy()

    for det in detections:
        color = _CLASS_COLORS.get(det.class_name, (255, 255, 255))
        x, y, w, h = det.bbox

        # 画框
        cv2.rectangle(disp, (x, y), (x + w, y + h), color, line_thickness)

        # 画质心
        cx, cy = int(det.centroid[0]), int(det.centroid[1])
        cv2.circle(disp, (cx, cy), 3, color, -1)

        # 标签
        if show_labels:
            label = det.class_name
            if show_confidence:
                label += f" {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            cv2.rectangle(disp, (x, y - th - 4), (x + tw, y), color, -1)
            cv2.putText(disp, label, (x, y - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1)

    return disp


def create_report(
    image: np.ndarray,
    detections: List[Detection],
    output_path: str,
    title: str = "Side-Scan Sonar Object Detection Report",
):
    """生成检测报告图像 —— 包含原始图 + 检测结果图并排。"""
    result = draw_detections(image, detections)

    if image.ndim == 2:
        original = cv2.cvtColor((np.clip(image, 0, 1) * 255).astype(np.uint8),
                                cv2.COLOR_GRAY2BGR)
    else:
        original = image.copy()

    # 并排显示
    h = max(original.shape[0], result.shape[0])
    pad_o = np.zeros((h - original.shape[0], original.shape[1], 3), dtype=np.uint8)
    pad_r = np.zeros((h - result.shape[0], result.shape[1], 3), dtype=np.uint8)
    original_padded = np.vstack([original, pad_o])
    result_padded = np.vstack([result, pad_r])

    combined = np.hstack([original_padded, result_padded])

    # 标题
    cv2.putText(combined, "Original", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(combined, "Detections", (original.shape[1] + 10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # 底部统计信息
    info_lines = [
        f"Total detections: {len(detections)}",
        *(f"  [{d.class_name}] conf={d.confidence:.2f} area={d.area:.0f}px" for d in detections[:10]),
    ]
    if len(detections) > 10:
        info_lines.append(f"  ... and {len(detections) - 10} more")

    y_off = h + 30
    for line in info_lines:
        cv2.putText(combined, line, (10, y_off),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        y_off += 18

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, combined)
    return combined


def show_detections(
    image: np.ndarray,
    detections: List[Detection],
    window_name: str = "SSS Detections",
    wait_key: bool = True,
):
    """在 OpenCV 窗口中显示检测结果。"""
    disp = draw_detections(image, detections)
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1200, 600)
    cv2.imshow(window_name, disp)
    if wait_key:
        print("按任意键关闭窗口...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
