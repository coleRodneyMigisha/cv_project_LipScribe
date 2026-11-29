"""CPU latency and size of the GRID models (F-08). Weights are random: latency does not depend on them.

  python scripts/benchmark_cpu.py      -> analysis/05_integrity_failures/cpu_benchmark.json

Times the neural forward pass of one 3 s clip (75 mouth crops, 300 log-Mel frames, batch 1).
Face detection, cropping, feature extraction and decoding are not included.
"""
import json, platform, sys, time
from pathlib import Path
import numpy as np, torch, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from lipscribe.models import build_model

torch.manual_seed(0)
batch = {"video": torch.rand(1, 1, 75, 96, 96), "features": torch.randn(1, 300, 80), "video_lengths": torch.tensor([75]),
         "feat_lengths": torch.tensor([300]), "input_lengths": torch.tensor([75]), "video_mask": torch.ones(1, 75, dtype=torch.bool)}
res = {"torch": torch.__version__, "threads": torch.get_num_threads(), "cpu": platform.processor()}
for name, cfg in [("B1", "b1_audio_only"), ("B2 v1", "b2_visual_only"), ("B2 v2", "b2_visual_only_v2"), ("B3 v2", "b3_concat_v2"), ("P4", "p_init_b1_b2_v2")]:
    m = build_model(yaml.safe_load(open(ROOT / f"configs/{cfg}.yaml", encoding="utf-8"))["model"]).eval()
    with torch.no_grad():
        for _ in range(3): m(batch)
        t = []
        for _ in range(30):
            s = time.perf_counter(); m(batch); t.append(time.perf_counter() - s)
    n = sum(p.numel() for p in m.parameters())
    res[name] = {"params_M": round(n / 1e6, 2), "float32_MB": round(n * 4 / 1e6, 1), "median_ms": round(1000 * float(np.median(t)), 1),
                 "p95_ms": round(1000 * float(np.percentile(t, 95)), 1), "rtf": round(float(np.median(t)) / 3, 4)}
print(json.dumps(res, indent=1))
(ROOT / "analysis/05_integrity_failures/cpu_benchmark.json").write_text(json.dumps(res, indent=1))
