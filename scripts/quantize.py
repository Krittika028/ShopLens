import sys
from pathlib import Path

import numpy as np
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from shoplens.config import load_config
from shoplens.data.dataset import DeepFashionInShop, build_transforms

# Usage: python scripts/quantize.py [percentile|minmax|entropy]
METHODS = {
    "percentile": CalibrationMethod.Percentile,
    "minmax": CalibrationMethod.MinMax,
    "entropy": CalibrationMethod.Entropy,
}
method_name = sys.argv[1] if len(sys.argv) > 1 else "minmax"
N_CALIB, BATCH = 100, 10

cfg = load_config()
art = Path(cfg["paths"]["artifacts"])
dc = cfg["data"]

src = art / "encoder_fp32.onnx"
pre = art / "encoder_fp32_pre.onnx"
dst = art / f"encoder_int8_rr_{method_name}.onnx"   # rr = reduce_range, one file per method

# 1. Pre-processing (graph optimisation); skipped if already done
if not pre.exists():
    quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)

# 2. Calibration data: training images, same preprocessing as inference
ds = DeepFashionInShop(dc["root"], "train", build_transforms(dc["image_size"], train=False))
rng = np.random.RandomState(cfg["seed"])
idx = rng.choice(len(ds), N_CALIB, replace=False)
batches = [np.stack([ds[int(i)][0].numpy() for i in idx[s:s + BATCH]])
           for s in range(0, N_CALIB, BATCH)]


class Reader(CalibrationDataReader):
    def __init__(self):
        self.it = iter(batches)

    def get_next(self):
        b = next(self.it, None)
        return None if b is None else {"image": b}


# 3. Quantize Conv layers only; projection head and normalisation stay fp32
print(f"calibration method: {method_name}, images: {N_CALIB}, reduce_range=True")
quantize_static(
    str(pre), str(dst), Reader(),
    quant_format=QuantFormat.QDQ,
    per_channel=True,
    reduce_range=True,
    weight_type=QuantType.QInt8,
    activation_type=QuantType.QUInt8,
    op_types_to_quantize=["Conv"],
    calibrate_method=METHODS[method_name],
)
print(f"{method_name}: {dst.stat().st_size / 1e6:.1f} MB -> {dst}")
