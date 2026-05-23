import struct
from pathlib import Path

import numpy as np

_XTF_MAGIC = 0xFACE


class SSSData:

    def __init__(self, image, metadata=None, filepath=None):
        self.image = image.astype(np.float32)
        self.metadata = metadata or {}
        self.filepath = filepath

    @property
    def shape(self):
        return self.image.shape

    @property
    def height(self):
        return self.image.shape[0]

    @property
    def width(self):
        return self.image.shape[1]

    def __repr__(self):
        return f"{self.__class__.__name__}(shape={self.shape}, filepath={self.filepath!r})"


def load_sss_data(filepath, normalize=True, dtype_out=np.float32):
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


def _load_image(path):
    try:
        from PIL import Image
        img = np.array(Image.open(path).convert("L"))
    except ImportError:
        import imageio
        img = imageio.imread(str(path))
        if img.ndim == 3:
            img = np.mean(img, axis=2)
    return {"image": img, "metadata": {"source": "image", "filename": path.name}}


def _load_numpy(path):
    arr = np.load(str(path))
    if isinstance(arr, np.lib.npyio.NpzFile):
        arr = arr[list(arr.files)[0]]
    if arr.ndim == 3:
        arr = np.mean(arr, axis=2)
    return {"image": arr, "metadata": {"source": "numpy", "filename": path.name}}


def _load_xtf(path):
    with open(path, "rb") as fh:
        raw = fh.read()

    if len(raw) < 1024:
        raise ValueError("文件太小，不是有效的 XTF 格式")

    magic = struct.unpack_from(">H", raw, 0)[0]
    if magic != _XTF_MAGIC:
        raise ValueError(f"XTF 魔数不匹配: 期望 0x{_XTF_MAGIC:04X}, 实际 0x{magic:04X}")

    file_header_size = struct.unpack_from(">H", raw, 16)[0]
    num_channels = struct.unpack_from(">H", raw, 992)[0]

    offset = file_header_size
    port_pings = []
    stbd_pings = []

    while offset + 256 <= len(raw):
        ping_magic = struct.unpack_from(">H", raw, offset)[0]
        if ping_magic != _XTF_MAGIC:
            offset += 1
            continue

        ping_header_size = struct.unpack_from(">H", raw, offset + 16)[0]
        num_samples = struct.unpack_from(">H", raw, offset + 56)[0]
        num_channels_ping = struct.unpack_from(">H", raw, offset + 58)[0]
        sample_format = raw[offset + 60]
        chan_type = raw[offset + 62]

        chan_header_offset = offset + 256
        chan_data_offset = offset + 256 + 64 * num_channels_ping

        for ch in range(min(num_channels_ping, 2)):
            ch_off = chan_header_offset + ch * 64
            ch_type = raw[ch_off]
            ch_samples = struct.unpack_from("<I", raw, ch_off + 4)[0]
            ch_volts = struct.unpack_from("<f", raw, ch_off + 12)[0]

            sample_bytes = ch_samples
            if chan_data_offset + sample_bytes > len(raw):
                break

            data = np.frombuffer(raw, dtype=np.uint8, count=sample_bytes, offset=chan_data_offset)
            data = data.astype(np.float32)

            if ch_type == 0:
                port_pings.append(data)
            elif ch_type == 1:
                stbd_pings.append(data)

            chan_data_offset += sample_bytes

        offset = chan_data_offset

    if port_pings and stbd_pings:
        max_len = max(max(len(p) for p in port_pings), max(len(p) for p in stbd_pings))
        waterfall = np.zeros((len(port_pings) + len(stbd_pings), max_len), dtype=np.float32)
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


def _normalize_image(img):
    vmin, vmax = np.percentile(img, 2), np.percentile(img, 98)
    if vmax - vmin < 1e-8:
        return np.zeros_like(img, dtype=np.float32)
    return ((img - vmin) / (vmax - vmin)).astype(np.float32)
