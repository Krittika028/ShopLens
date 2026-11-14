from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from shoplens.config import load_config
from shoplens.models.encoder import Encoder

cfg = load_config()
art = Path(cfg["paths"]["artifacts"])
size = cfg["data"]["image_size"]

model = Encoder(cfg["model"]["backbone"], embed_dim=cfg["model"]["embed_dim"], pretrained=False)
model.load_state_dict(torch.load(art / "triplet_best.pt", map_location="cpu"))
model.eval()

path = art / "encoder_fp32.onnx"
torch.onnx.export(
    model, torch.randn(1, 3, size, size), str(path),
    input_names=["image"], output_names=["embedding"],
    dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}},  # any batch size
    opset_version=17,
    dynamo=False,
)
onnx.checker.check_model(onnx.load(str(path)))

# Verify: ONNX output should match PyTorch output
sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
x = torch.randn(4, 3, size, size)
with torch.no_grad():
    ref = model(x).numpy()
out = sess.run(None, {"image": x.numpy()})[0]
print("max abs diff vs PyTorch:", float(np.abs(ref - out).max()))
print("fp32 ONNX size (MB):", round(path.stat().st_size / 1e6, 1))
