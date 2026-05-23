"""侧扫声纳数据加载模块。

支持：图像格式 (PNG/TIFF/JPEG) 及 XTF 格式（当安装 pyxtf 时）。
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

import numpy as np

# XTF 文件头魔数
_XTF_MAGIC = 0xFACE


class SSSData:
    """侧扫声纳数据对象 —— 统一封装。"""

    def __init__(
        self,
        image: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None,
        filepath: Optional[str] = None,
    ):
        self.image = image.astype(np.float32)
        self.metadata = metadata or {}
        self.filepath = filepath

    @property
    def shape(self) -> Tuple[int, int]:
        return self.image.shape

    @property
    def height(self) -> int:
        return self.image.shape[0]

    @property
    def width(self) -> int:
        return self.image.shape[1]

    def __repr__(self) -> str:
        cls = self.__class__.__name__
        return f"{cls}(shape={self.shape}, filepath={self.filepath!r})"


# ---------------------------------------------------------------------------
# 公开入口
# ---------------------------------------------------------------------------

def load_sss_data(
    filepath: str,
    normalize: bool = True,
    dtype_out: type = np.float32,
) -> SSSData:
    """加载侧扫声纳数据（自动识别格式）。"""
    path = Path(filepath)
    ext = path.suffix.lower()

    if ext in (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"):
        data = _load_image(path)
    elif ext in (".xtf", ".xtf2"):
        data = _load_xtf(path)
    elif ext in (".npy", ".npz"):
        data = _load_numpy(path)
    else:
        raise ValueError(f"不支持的文件格式: {ext}")

    img = data["image"].astype(dtype_out)
    if normalize:
        img = _normalize_image(img)

    return SSSData(image=img, metadata=data.get("metadata", {}), filepath=str(path))


# ---------------------------------------------------------------------------
# 图像格式
# ---------------------------------------------------------------------------

def _load_image(path: Path) -> Dict[str, Any]:
    """简单位置：通过 PIL 或 imageio 加载图像。"""
    try:
        from PIL import Image
        img = np.array(Image.open(path).convert("L"))
    except ImportError:
        import imageio
        img = imageio.imread(str(path))
        if img.ndim == 3:
            img = np.mean(img, axis=2)  # RGB -> 灰度
    return {"image": img, "metadata": {"source": "image", "filename": path.name}}


# ---------------------------------------------------------------------------
# NumPy 格式
# ---------------------------------------------------------------------------

def _load_numpy(path: Path) -> Dict[str, Any]:
    arr = np.load(str(path))
    if isinstance(arr, np.lib.npyio.NpzFile):
        arr = arr[list(arr.files)[0]]
    if arr.ndim == 3:
        arr = np.mean(arr, axis=2)
    return {"image": arr, "metadata": {"source": "numpy", "filename": path.name}}


# ---------------------------------------------------------------------------
# XTF 格式（简化解析）
# ---------------------------------------------------------------------------

def _load_xtf(path: Path) -> Dict[str, Any]:
    """XTF(eXtended Triton Format) 解析器。

    实现 XTF Rev 26+ 规范的核心字段。XTF 采用大端序，由文件头 + N 个 ping
    记录组成，每个 ping 包含通道头 + 采样数据。
    """
    with open(path, "rb") as fh:
        raw = fh.read()

    if len(raw) < 1024:
        raise ValueError("文件太小，不是有效的 XTF 格式")

    # ---- 文件头 (1024 bytes) ----
    magic = struct.unpack_from(">H", raw, 0)[0]
    if magic != _XTF_MAGIC:
        raise ValueError(f"XTF 魔数不匹配: 期望 0x{_XTF_MAGIC:04X}, 实际 0x{magic:04X}")

    header_type = raw[2]
    file_header_size = struct.unpack_from(">H", raw, 16)[0]  # offset 16
    num_channels = struct.unpack_from(">H", raw, 992)[0]  # offset 992

    # ---- 解析 ping 记录 ----
    offset = file_header_size
    port_pings: list = []
    stbd_pings: list = []

    while offset + 256 <= len(raw):
        # Ping 头
        ping_magic = struct.unpack_from(">H", raw, offset)[0]
        if ping_magic != _XTF_MAGIC:
            offset += 1  # 尝试对齐
            continue

        ping_header_size = struct.unpack_from(">H", raw, offset + 16)[0]
        num_samples = struct.unpack_from(">H", raw, offset + 56)[0]
        num_channels_ping = struct.unpack_from(">H", raw, offset + 58)[0]
        sample_format = raw[offset + 60]
        chan_type = raw[offset + 62]  # 0=port, 1=starboard, 2=bathymetry

        # 通道头偏移
        chan_header_offset = offset + 256
        chan_data_offset = offset + 256 + 64 * num_channels_ping

        for ch in range(min(num_channels_ping, 2)):
            ch_off = chan_header_offset + ch * 64
            ch_type = raw[ch_off]
            ch_samples = struct.unpack_from("<I", raw, ch_off + 4)[0]
            ch_volts = struct.unpack_from("<f", raw, ch_off + 12)[0]

            sample_bytes = ch_samples  # 1 byte per sample for envelope data
            if ch_data_offset + sample_bytes > len(raw):
                break

            data = np.frombuffer(raw, dtype=np.uint8, count=sample_bytes, offset=chan_data_offset)
            data = data.astype(np.float32)

            if ch_type == 0:  # port
                port_pings.append(data)
            elif ch_type == 1:  # stbd
                stbd_pings.append(data)

            chan_data_offset += sample_bytes

        offset = chan_data_offset

    # ---- 构建瀑布图 ----
    if port_pings and stbd_pings:
        max_len = max(max(len(p) for p in port_pings), max(len(p) for p in stbd_pings))
        waterfall = np.zeros((len(port_pings) + len(stbd_pings), max_len), dtype=np.float32)
        # 左舷（翻转使海底线居中）
        for i, ping in enumerate(reversed(port_pings)):
            waterfall[i, : len(ping)] = ping[::-1]
        for i, ping in enumerate(stbd_pings):
            waterfall[len(port_pings) + i, : len(ping)] = ping
    elif port_pings:
        max_len = max(len(p) for p in port_pings)
        waterfall = np.zeros((len(port_pings), max_len), dtype=np.float32)
        for i, ping in enumerate(port_pings):
            waterfall[i, : len(ping)] = ping
    else:
        raise ValueError("未找到有效声纳通道数据")

    metadata = {
        "source": "xtf",
        "filename": path.name,
        "num_channels": num_channels,
        "num_pings": len(port_pings) + len(stbd_pings),
    }
    return {"image": waterfall, "metadata": metadata}


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------

def _normalize_image(img: np.ndarray) -> np.ndarray:
    vmin, vmax = np.percentile(img, 2), np.percentile(img, 98)
    if vmax - vmin < 1e-8:
        return np.zeros_like(img, dtype=np.float32)
    return ((img - vmin) / (vmax - vmin)).astype(np.float32)
