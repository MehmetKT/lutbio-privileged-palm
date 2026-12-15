"""Resource measurements: parameters, latency per sample and peak GPU memory of each component.
Usage: python scripts/benchmark.py  (needs the cached Hugging Face weights)"""
import json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.embed import build_encoder
from src.heads import Head
from transformers import WavLMForXVector
res = {}
def timeit(fn, n=30, warm=5):
    for _ in range(warm): fn()
    if torch.cuda.is_available(): torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n): fn()
    if torch.cuda.is_available(): torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000
for dev in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
    torch.set_num_threads(8)
    enc = build_encoder("vit_base_patch14_dinov2.lvd142m", dev, 224); x = torch.randn(1, 3, 224, 224, device=dev)
    wav = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval().to(dev); a = torch.randn(1, 16000 * 4, device=dev)
    head = Head(d_in=768).eval().to(dev); e = torch.randn(1, 768, device=dev)
    if dev == "cuda": torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        r = {"image_encoder_ms": timeit(lambda: enc(x)), "voice_encoder_ms_4s": timeit(lambda: wav(input_values=a), n=20),
             "head_ms": timeit(lambda: head(e), n=200)}
    if dev == "cuda": r["peak_gpu_mem_MB"] = torch.cuda.max_memory_allocated() / 2**20
    res[dev] = {k: round(v, 2) for k, v in r.items()}
res["params_M"] = {"dinov2_vitb14": round(sum(p.numel() for p in enc.parameters()) / 1e6, 1),
                   "wavlm_base_plus_sv": round(sum(p.numel() for p in wav.parameters()) / 1e6, 1),
                   "head_image": round(sum(p.numel() for p in Head(d_in=768).parameters()) / 1e6, 3),
                   "head_voice": round(sum(p.numel() for p in Head(d_in=512).parameters()) / 1e6, 3)}
res["template_bytes_per_modality"] = 256 * 4
res["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
json.dump(res, open("results/benchmark.json", "w"), indent=1); print(json.dumps(res, indent=1))
