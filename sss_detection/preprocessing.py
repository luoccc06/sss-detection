import cv2
import numpy as np
from scipy import ndimage, signal

from .config import PreprocessConfig


def preprocess(image, config, slant_range=None):
    img = image.copy()

    if config.tvg_enabled:
        img = _apply_tvg(img, alpha=config.tvg_alpha)

    if config.slant_range_correct:
        img = _slant_range_correction(
            img,
            altitude=config.platform_altitude,
            beam_angle=config.beam_angle,
            slant_range=slant_range,
        )

    if config.denoise_method != "none":
        img = _denoise(img, config)

    img = _normalize(img, config)

    if config.bottom_tracking:
        bottom_line = _track_bottom(img, window=config.bottom_window)
        img = _mask_water_column(img, bottom_line)

    return img.astype(np.float32)


def _apply_tvg(img, alpha=0.03):
    rows = img.shape[0]
    ranges = np.arange(rows, dtype=np.float32)
    gain = np.exp(alpha * ranges)
    gain = np.clip(gain, 1.0, 100.0)
    return img * gain[:, np.newaxis]


def _slant_range_correction(img, altitude=10.0, beam_angle=60.0, slant_range=None):
    rows, cols = img.shape
    half_beam = np.radians(beam_angle / 2)

    if slant_range is None:
        slant_max = altitude / np.cos(half_beam)
        slant = np.linspace(altitude, slant_max, cols)
    else:
        slant = slant_range

    ground = np.sqrt(np.maximum(slant ** 2 - altitude ** 2, 0))
    ground_uniform = np.linspace(ground[0], ground[-1], cols)

    corrected = np.zeros_like(img)
    for r in range(rows):
        corrected[r, :] = np.interp(ground_uniform, ground, img[r, :])

    return corrected


def _denoise(img, config):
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


def _normalize(img, config):
    if config.normalize_method == "minmax":
        vmin, vmax = img.min(), img.max()
    elif config.normalize_method == "percentile":
        vmin = np.percentile(img, config.percentile_low)
        vmax = np.percentile(img, config.percentile_high)
    elif config.normalize_method == "zscore":
        mu, std = img.mean(), img.std()
        return (img - mu) / max(std, 1e-8)
    else:
        return img

    denom = vmax - vmin
    if denom < 1e-8:
        return np.zeros_like(img, dtype=np.float32)
    return ((img - vmin) / denom).astype(np.float32)


def _track_bottom(img, window=50):
    rows, cols = img.shape
    grad = np.abs(cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3))
    bottom = np.zeros(cols, dtype=np.int32)

    for c in range(cols):
        half = window // 2
        center = rows // 2
        lo = max(0, center - half)
        hi = min(rows, center + half)
        col_grad = grad[lo:hi, c]
        bottom[c] = lo + np.argmax(col_grad)

    bottom = ndimage.median_filter(bottom, size=11)
    return bottom


def _mask_water_column(img, bottom_line):
    result = img.copy()
    for c, b in enumerate(bottom_line):
        result[:b, c] = 0
    return result
