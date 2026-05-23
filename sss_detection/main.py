import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sss_detection.config import PipelineConfig, PreprocessConfig, DetectorConfig
from sss_detection.pipeline import SSSDetectionPipeline


def build_parser():
    p = argparse.ArgumentParser(description="侧扫声纳 (Side-Scan Sonar) 异物识别系统")

    p.add_argument("-i", "--input", required=True, help="输入文件路径或 glob 模式")
    p.add_argument("-o", "--out", default="./output", help="输出目录")
    p.add_argument("--batch", action="store_true", help="批量处理")

    p.add_argument("--method", default="cfar_shadow",
                   choices=["cfar_shadow", "morphology", "deep_learning"],
                   help="检测方法")
    p.add_argument("--dl-model", default="", help="深度学习模型路径")

    p.add_argument("--no-tvg", action="store_true", help="关闭 TVG 增益补偿")
    p.add_argument("--no-slant", action="store_true", help="关闭斜距校正")
    p.add_argument("--denoise", default="bilateral",
                   choices=["bilateral", "median", "gaussian", "none"], help="去噪方法")
    p.add_argument("--altitude", type=float, default=10.0, help="平台高度 (m)")
    p.add_argument("--beam-angle", type=float, default=60.0, help="波束开角 (deg)")

    p.add_argument("--min-shadow", type=int, default=20, help="最小阴影面积 (px)")
    p.add_argument("--min-highlight", type=int, default=15, help="最小高亮面积 (px)")
    p.add_argument("--pair-dist", type=int, default=100, help="亮点-阴影最大配对距离")

    p.add_argument("--classifier", default="rule_based",
                   choices=["rule_based", "svm", "cnn"], help="分类方法")
    p.add_argument("--svm-model", default="", help="SVM 模型路径")
    p.add_argument("--resolution", type=float, default=0.05, help="分辨率 m/px")

    p.add_argument("--no-vis", action="store_true", help="不显示可视化窗口")
    p.add_argument("--no-report", action="store_true", help="不生成报告图像")

    return p


def main():
    args = build_parser().parse_args()

    pre_cfg = PreprocessConfig(
        tvg_enabled=not args.no_tvg,
        slant_range_correct=not args.no_slant,
        denoise_method=args.denoise,
        platform_altitude=args.altitude,
        beam_angle=args.beam_angle,
    )
    det_cfg = DetectorConfig(
        method=args.method,
        min_shadow_area=args.min_shadow,
        min_highlight_area=args.min_highlight,
        candidate_pair_distance_max=args.pair_dist,
        model_path=args.dl_model,
    )
    cfg = PipelineConfig(
        preprocess=pre_cfg,
        detector=det_cfg,
        pixel_resolution=args.resolution,
        output_dir=args.out,
    )
    cfg.classifier.method = args.classifier
    cfg.classifier.svm_model_path = args.svm_model

    pipeline = SSSDetectionPipeline(cfg)

    if args.batch or "*" in args.input or "?" in args.input:
        results = pipeline.run_batch(args.input, visualize=not args.no_vis)
        total = sum(len(v) for v in results.values())
        print(f"\n处理 {len(results)} 个文件, 共 {total} 个目标")
    else:
        detections = pipeline.run_file(
            args.input,
            visualize=not args.no_vis,
            output_report=not args.no_report,
        )
        print(f"\n检测到 {len(detections)} 个目标")
        for d in sorted(detections, key=lambda x: x.confidence, reverse=True):
            print(f"  [{d.class_name}] conf={d.confidence:.3f} "
                  f"bbox={d.bbox} area={d.area:.0f}px")


if __name__ == "__main__":
    main()
