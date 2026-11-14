import sys
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from shoplens.config import load_config
from shoplens.data.dataset import DeepFashionInShop, build_transforms

# Usage: python scripts/quantize_ex.py [n_first] [n_last]
#   n_first = number of Conv layers kept in fp32 at the START of the network
#   n_last  = number of Conv layers kept in fp32 at the END of the network
n_first = int(sys.argv[1]) if len(sys.argv) > 1 else 1
n_last = int(sys.argv[2]) if len(sys.argv) > 2 else 3     # last ResNet50 block = 3 convs
N_CALIB, BATCH = 100, 10

cfg = load_config()
art = Path(cfg["paths"]["artifacts"])
dc = cfg["data"]

src = art / "encoder_fp32.onnx"
pre = art / "encoder_fp32_pre.onnx"
dst = art / f"encoder_int8_rr_ex{n_first}_{n_last}.onnx"

if not pre.exists():
    quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)

# Choose layers to keep in fp32, by position in the graph
convs = [n.name for n in onnx.load(str(pre)).graph.node if n.op_type == "Conv"]
exclude = convs[:n_first] + (convs[-n_last:] if n_last > 0 else [])
print(f"total Conv layers: {len(convs)}")
print("kept in fp32:", exclude)

# Calibration data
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


quantize_static(
    str(pre), str(dst), Reader(),
    quant_format=QuantFormat.QDQ,
    per_channel=True,
    reduce_range=True,
    weight_type=QuantType.QInt8,
    activation_type=QuantType.QUInt8,
    op_types_to_quantize=["Conv"],
    nodes_to_exclude=exclude,
    calibrate_method=CalibrationMethod.MinMax,
)
print(f"saved {dst.name}: {dst.stat().st_size / 1e6:.1f} MB")
