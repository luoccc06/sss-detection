"""侧扫声纳预处理流水线。

主要步骤:
  1. 时变增益(TVG)补偿
  2. 斜距校正
  3. 去噪
  4. 归一化
  5. 海底线跟踪（可选）
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from scipy import ndimage, signal

from .config import PreprocessConfig


# =============================================================================
# 预处理流水线
# =============================================================================

def preprocess(
    image: np.ndarray,
    config: PreprocessConfig,
    slant_range: Optional[np.ndarray] = None,
) -> np.ndarray:
    """执行完整预处理流水线，返回处理后的图像。

    Parameters
    ----------
    image: 原始声纳图像 (H, W), float32
    config: 预处理配置
    slant_range: 斜距数组，形状 (W,)，单位与 altitude 一致；为 None 时自动推算
    """
    img = image.copy()

    # 1. 时变增益
    if config.tvg_enabled:
        img = _apply_tvg(img, alpha=config.tvg_alpha)

    # 2. 斜距校正
    if config.slant_range_correct:
        img = _slant_range_correction(
            img,
            altitude=config.platform_altitude,
            beam_angle=config.beam_angle,
            slant_range=slant_range,
        )

    # 3. 去噪
    if config.denoise_method != "none":
        img = _denoise(img, config)

    # 4. 归一化
    img = _normalize(img, config)

    # 5. 海底线跟踪 (可选)
    if config.bottom_tracking:
        bottom_line = _track_bottom(img, window=config.bottom_window)
        # 将海底线以上的水柱区置零
        img = _mask_water_column(img, bottom_line)

    return img.astype(np.float32)


# =============================================================================
# 各步骤实现
# =============================================================================

def _apply_tvg(img: np.ndarray, alpha: float = 0.03) -> np.ndarray:
    """时变增益补偿 —— 补偿声波随距离的衰减。

    增益函数: G(r) = exp(alpha * r)，r 为沿 track 方向的行索引。
    """
    rows = img.shape[0]
    ranges = np.arange(rows, dtype=np.float32)
    gain = np.exp(alpha * ranges)
    gain = np.clip(gain, 1.0, 100.0)  # 防止增益过大
    return img * gain[:, np.newaxis]


def _slant_range_correction(
    img: np.ndarray,
    altitude: float = 10.0,
    beam_angle: float = 60.0,
    slant_range: Optional[np.ndarray] = None,
) -> np.ndarray:
    """斜距校正 —— 将斜距映射到地距 (ground range)。

    s = sqrt(r^2 - h^2)，其中 r=斜距, h=高度。
    这里假设每行对应一段斜距，通过插值重采样到均匀地距网格。
    """
    rows, cols = img.shape
    half_beam = np.radians(beam_angle / 2)

    if slant_range is None:
        # 推算斜距：假设近端正下方，远端对应最大斜距
        slant_max = altitude / np.cos(half_beam)
        slant = np.linspace(altitude, slant_max, cols)
    else:
        slant = slant_range

    # 地距
    ground = np.sqrt(np.maximum(slant**2 - altitude**2, 0))
    ground_uniform = np.linspace(ground[0], ground[-1], cols)

    corrected = np.zeros_like(img)
    for r in range(rows):
        corrected[r, :] = np.interp(ground_uniform, ground, img[r, :])

    return corrected


def _denoise(img: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    img_u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)

    if config.denoise_method == "bilateral":
        denoised = cv2.bilateralFilter(
            img_u8, config.bilateral_d,
            config.bilateral_sigma_color,
            config.bilateral_sigma_space,
        )
        return denoised.astype(np.float32) / 255.0
    elif config.denoise_method == "median":
        k = config.median_kernel
        denoised = cv2.medianBlur(img_u8, k)
        return denoised.astype(np.float32) / 255.0
    elif config.denoise_method == "gaussian":
        denoised = cv2.GaussianBlur(img_u8, (5, 5), 1.0)
        return denoised.astype(np.float32) / 255.0
    return img


def _normalize(img: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    if config.normalize_method == "minmax":
        vmin, vmax = img.min(), img.max()
    elif config.normalize_method == "percentile":
        vmin, vmax = np.percentile(img, config.percentile_low), np.percentile(
            img, config.percentile_high
        )
    elif config.normalize_method == "zscore":
        mu, std = img.mean(), img.std()
        return (img - mu) / max(std, 1e-8)
    else:
        return img

    denom = vmax - vmin
    if denom < 1e-8:
        return np.zeros_like(img, dtype=np.float32)
    return ((img - vmin) / denom).astype(np.float32)


def _track_bottom(img: np.ndarray, window: int = 50) -> np.ndarray:
    """简单海底线跟踪 —— 每列寻找最大梯度位置。

    返回 bottom_line，形状 (W,)，值为各行索引。
    """
    rows, cols = img.shape
    # 沿行方向做梯度 (Sobel)
    grad = np.abs(cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3))
    bottom = np.zeros(cols, dtype=np.int32)

    for c in range(cols):
        # 在窗口中找最大梯度位置
        half = window // 2
        # 从图像中间区域搜索
        center = rows // 2
        lo = max(0, center - half)
        hi = min(rows, center + half)
        col_grad = grad[lo:hi, c]
        bottom[c] = lo + np.argmax(col_grad)

    # 中值滤波平滑
    bottom = ndimage.median_filter(bottom, size=11)
    return bottom


def _mask_water_column(img: np.ndarray, bottom_line: np.ndarray) -> np.ndarray:
    """将水柱区（海底线以上）置零。"""
    result = img.copy()
    for c, b in enumerate(bottom_line):
        result[:b, c] = 0
    return result
