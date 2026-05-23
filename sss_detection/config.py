"""侧扫声纳异物识别 —— 可配置参数集中管理。"""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class PreprocessConfig:
    """预处理参数"""

    # -------- 辐射校正 --------
    tvg_enabled: bool = True
    tvg_alpha: float = 0.03  # TVG 增益系数（dB/m），海水约 0.02-0.05

    # -------- 几何校正 --------
    slant_range_correct: bool = True  # 斜距校正
    platform_altitude: float = 10.0  # 平台高度 (m)
    beam_angle: float = 60.0  # 波束开角 (deg)

    # -------- 去噪 --------
    denoise_method: str = "bilateral"  # bilateral / median / gaussian / none
    bilateral_d: int = 5
    bilateral_sigma_color: float = 75.0
    bilateral_sigma_space: float = 75.0
    median_kernel: int = 3

    # -------- 归一化 --------
    normalize_method: str = "minmax"  # minmax / zscore / percentile
    percentile_low: float = 2.0
    percentile_high: float = 98.0

    # -------- 海底线跟踪 --------
    bottom_tracking: bool = True
    bottom_window: int = 50  # 搜索窗口 (像素)


@dataclass
class DetectorConfig:
    """目标检测参数"""

    method: str = "cfar_shadow"  # cfar_shadow / morphology / deep_learning

    # -------- CFAR --------
    guard_cells: int = 10
    reference_cells: int = 30
    false_alarm_rate: float = 1e-4
    cfar_threshold_db: float = 8.0  # dB

    # -------- 阴影检测 --------
    shadow_threshold_percentile: float = 10.0  # 阴影暗区百分位
    highlight_threshold_percentile: float = 90.0  # 高亮区百分位
    min_shadow_area: int = 20  # 最小阴影面积 (px)
    min_highlight_area: int = 15  # 最小高亮面积
    shadow_elongation_min: float = 2.0  # 阴影最小长宽比
    candidate_pair_distance_max: int = 100  # 亮点-阴影最大配对距离

    # -------- 形态学 --------
    morph_open_kernel: Tuple[int, int] = (3, 3)
    morph_close_kernel: Tuple[int, int] = (7, 7)

    # -------- 深度学习 --------
    model_path: str = ""
    confidence_threshold: float = 0.5
    nms_iou_threshold: float = 0.45
    input_size: Tuple[int, int] = (640, 640)


@dataclass
class ClassifierConfig:
    """分类器参数"""

    method: str = "rule_based"  # rule_based / svm / cnn
    svm_model_path: str = ""
    cnn_model_path: str = ""

    # 基于规则的分类阈值
    mine_like_max_dims: Tuple[float, float] = (3.0, 3.0)  # 水雷类目标最大尺寸 (m)
    wreck_like_min_dims: Tuple[float, float] = (5.0, 5.0)  # 沉船类最小尺寸 (m)


@dataclass
class PipelineConfig:
    """总流水线配置"""

    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)

    # 全局
    pixel_resolution: float = 0.05  # 每像素分辨率 (m/px)
    output_dir: str = "./output"
    save_intermediate: bool = False
    verbose: bool = True
