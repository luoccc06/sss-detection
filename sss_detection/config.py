from dataclasses import dataclass, field


@dataclass
class PreprocessConfig:
    tvg_enabled: bool = True
    tvg_alpha: float = 0.03
    slant_range_correct: bool = True
    platform_altitude: float = 10.0
    beam_angle: float = 60.0
    denoise_method: str = "bilateral"
    bilateral_d: int = 5
    bilateral_sigma_color: float = 75.0
    bilateral_sigma_space: float = 75.0
    median_kernel: int = 3
    normalize_method: str = "minmax"
    percentile_low: float = 2.0
    percentile_high: float = 98.0
    bottom_tracking: bool = True
    bottom_window: int = 50


@dataclass
class DetectorConfig:
    method: str = "cfar_shadow"
    guard_cells: int = 10
    reference_cells: int = 30
    false_alarm_rate: float = 1e-4
    cfar_threshold_db: float = 8.0
    shadow_threshold_percentile: float = 10.0
    highlight_threshold_percentile: float = 90.0
    min_shadow_area: int = 20
    min_highlight_area: int = 15
    shadow_elongation_min: float = 2.0
    candidate_pair_distance_max: int = 100
    morph_open_kernel: tuple = (3, 3)
    morph_close_kernel: tuple = (7, 7)
    model_path: str = ""
    confidence_threshold: float = 0.5
    nms_iou_threshold: float = 0.45
    input_size: tuple = (640, 640)


@dataclass
class ClassifierConfig:
    method: str = "rule_based"
    svm_model_path: str = ""
    cnn_model_path: str = ""
    mine_like_max_dims: tuple = (3.0, 3.0)
    wreck_like_min_dims: tuple = (5.0, 5.0)


@dataclass
class PipelineConfig:
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    pixel_resolution: float = 0.05
    output_dir: str = "./output"
    save_intermediate: bool = False
    verbose: bool = True
