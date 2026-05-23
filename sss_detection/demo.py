import numpy as np

from sss_detection.config import PipelineConfig
from sss_detection.pipeline import SSSDetectionPipeline


def generate_synthetic_sonar(rows=600, cols=400, noise_level=0.02, num_objects=5, seed=42):
    rng = np.random.default_rng(seed)

    gradient = (0.5 - 0.3 * np.arange(rows, dtype=np.float32) / rows).reshape(-1, 1)
    background = np.broadcast_to(gradient, (rows, cols)).copy()
    background += rng.normal(0, noise_level, (rows, cols))

    speckle = rng.gamma(shape=5, scale=1/5, size=(rows, cols))
    image = background * speckle

    for _ in range(num_objects):
        obj_r = rng.integers(100, rows - 50)
        obj_c = rng.integers(50, cols - 80)
        obj_w = rng.integers(6, 20)
        obj_h = rng.integers(6, 15)

        highlight_val = rng.uniform(1.5, 2.5)
        hl_mask = np.zeros((rows, cols), dtype=bool)
        hl_r1 = max(0, obj_r)
        hl_r2 = min(rows, obj_r + obj_h)
        hl_c1 = max(0, obj_c)
        hl_c2 = min(cols, obj_c + obj_w)
        hl_mask[hl_r1:hl_r2, hl_c1:hl_c2] = True
        image[hl_mask] *= highlight_val

        shadow_len = rng.integers(obj_h * 2, obj_h * 5)
        shadow_val = rng.uniform(0.1, 0.3)
        sh_mask = np.zeros((rows, cols), dtype=bool)
        sh_r1 = obj_r + obj_h
        sh_r2 = min(rows, sh_r1 + shadow_len)
        sh_c1 = obj_c
        sh_c2 = obj_c + obj_w
        sh_mask[sh_r1:sh_r2, sh_c1:sh_c2] = True
        image[sh_mask] *= shadow_val

    image = np.clip(image, 0, None)
    vmin, vmax = np.percentile(image, 2), np.percentile(image, 98)
    if vmax > vmin:
        image = (image - vmin) / (vmax - vmin)
    return image.astype(np.float32)


def main():
    print("=" * 60)
    print("侧扫声纳异物识别 — 演示（使用模拟数据）")
    print("=" * 60)

    print("\n[1] 生成模拟声纳图像 (600x400, 5个模拟异物)...")
    synthetic = generate_synthetic_sonar(rows=600, cols=400, num_objects=5, seed=42)
    print(f"    图像尺寸: {synthetic.shape}, 值域: [{synthetic.min():.3f}, {synthetic.max():.3f}]")

    config = PipelineConfig()
    config.preprocess.denoise_method = "bilateral"
    config.verbose = True
    config.output_dir = "./output"

    print("\n[2] 运行检测流水线...")
    pipeline = SSSDetectionPipeline(config)
    detections = pipeline.run(
        synthetic,
        output_filename="demo",
        visualize=True,
        output_report=True,
    )

    print(f"\n[3] 结果: 共检测到 {len(detections)} 个目标")
    for i, det in enumerate(detections, 1):
        f = det.features
        print(f"  #{i} [{det.class_name}] conf={det.confidence:.3f} "
              f"bbox={det.bbox} area={det.area:.0f}px "
              f"shadow={f.get('shadow_area', 'N/A')} "
              f"contrast={f.get('contrast', float('nan')):.3f}")

    print("\n完成！报告已保存到 ./output/demo_report.png")


if __name__ == "__main__":
    main()
