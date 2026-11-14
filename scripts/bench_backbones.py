import time

import numpy as np
import torch

from shoplens.models.encoder import Encoder

torch.set_num_threads(1)          # mimic a small container

CANDIDATES = [
    "resnet50",
    "mobilenetv3_large_100",
    "efficientnet_b0",
    "mobilenetv4_conv_medium",
    "convnext_nano",
    "clip_vit_b32",
]

x = torch.randn(1, 3, 224, 224)
print(f"{'backbone':26s} {'params_M':>9s} {'fp32_MB':>8s} {'p50_ms':>8s} {'p95_ms':>8s}")
for name in CANDIDATES:
    try:
        m = Encoder(name, embed_dim=256, pretrained=False).eval()
    except Exception as e:
        print(f"{name:26s} skipped: {str(e)[:60]}")
        continue
    params = sum(p.numel() for p in m.parameters()) / 1e6
    with torch.no_grad():
        for _ in range(5):
            m(x)
        t = []
        for _ in range(40):
            s = time.perf_counter()
            m(x)
            t.append((time.perf_counter() - s) * 1000)
    print(f"{name:26s} {params:9.1f} {params * 4:8.0f} "
          f"{np.percentile(t, 50):8.1f} {np.percentile(t, 95):8.1f}")
