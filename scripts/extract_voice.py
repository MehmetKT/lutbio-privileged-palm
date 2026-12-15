"""Voice embeddings with a frozen speaker-verification model (WavLM-Base-Plus x-vector, microsoft/wavlm-base-plus-sv).
Writes .cache/views/voice.npz (emb[n_files, views, 512]; view 0 clean, others augmented with noise at
SNR 10-30 dB, speed 0.95-1.05 and gain) and .cache/views/voice_degraded.npz (noise5: white noise at
SNR 5 dB; telephone: 8 kHz band limit), used only at test time.
Usage: python scripts/extract_voice.py --data /path/to/LUTBIO/data --index data_index/file_index.csv"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch, librosa
from transformers import AutoFeatureExtractor, WavLMForXVector

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--index", default="data_index/file_index.csv")
ap.add_argument("--views", type=int, default=10); ap.add_argument("--out", default=".cache/views")
ap.add_argument("--model", default="microsoft/wavlm-base-plus-sv"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
idx = pd.read_csv(a.index, dtype={"subject": str})
d = idx[idx.modality == "voice"].reset_index(drop=True)
fe = AutoFeatureExtractor.from_pretrained(a.model)
model = WavLMForXVector.from_pretrained(a.model).eval().to(dev)
SR = 16000

def add_noise(x, snr_db):
    p = np.mean(x ** 2) + 1e-12
    return x + rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), x.shape).astype(np.float32)

def augment(x):
    x = librosa.effects.time_stretch(x, rate=float(rng.uniform(0.95, 1.05)))
    x = add_noise(x, rng.uniform(10, 30))
    return (x * rng.uniform(0.6, 1.4)).astype(np.float32)

@torch.no_grad()
def embed(waves):
    inp = fe(waves, sampling_rate=SR, return_tensors="pt", padding=True).to(dev)
    e = model(**inp).embeddings
    return torch.nn.functional.normalize(e, dim=1).cpu().numpy()

waves = [librosa.load(os.path.join(a.data, p), sr=SR, mono=True)[0] for p in d.relpath]
t0 = time.time()
V = []
for v in range(a.views):
    batch = waves if v == 0 else [augment(w) for w in waves]
    V.append(np.concatenate([embed(batch[i:i + 16]) for i in range(0, len(batch), 16)]))
emb = np.stack(V, 1).astype(np.float32)
np.savez(os.path.join(a.out, "voice.npz"), emb=emb, subject=d.subject.values, relpath=d.relpath.values)
deg = {}
deg["noise5"] = np.concatenate([embed([add_noise(w, 5) for w in waves[i:i + 16]]) for i in range(0, len(waves), 16)])
tel = [librosa.resample(librosa.resample(w, orig_sr=SR, target_sr=8000), orig_sr=8000, target_sr=SR) for w in waves]
deg["telephone"] = np.concatenate([embed(tel[i:i + 16]) for i in range(0, len(tel), 16)])
np.savez(os.path.join(a.out, "voice_degraded.npz"), subject=d.subject.values, relpath=d.relpath.values, **deg)
print("voice", emb.shape, f"{time.time()-t0:.0f}s", {k: v.shape for k, v in deg.items()})
