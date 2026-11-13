# encoder.py
from pathlib import Path
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer
from tqdm import tqdm

MODEL_DIR = Path(__file__).parent / "models" / "bge-m3-int8"

class BgeM3Int8:
    def __init__(self, model_dir: Path = MODEL_DIR, max_length: int = 1024):
        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            str(model_dir / "onnx" / "model_int8.onnx"),
            so, providers=["CPUExecutionProvider"],
        )
        self.input_names = {i.name for i in self.sess.get_inputs()}
        self.max_length = max_length

    def encode(self, texts, normalize_embeddings=True, batch_size=32,
               show_progress_bar=False):
        single = isinstance(texts, str)
        if single:
            texts = [texts]
        it = range(0, len(texts), batch_size)
        if show_progress_bar:
            it = tqdm(it, total=(len(texts) + batch_size - 1) // batch_size,
                      unit="batch", desc="embed", leave=False)
        out = []
        for i in it:
            enc = self.tok(
                texts[i:i + batch_size], padding=True, truncation=True,
                max_length=self.max_length, return_tensors="np",
            )
            feed = {k: v for k, v in enc.items() if k in self.input_names}
            last_hidden = self.sess.run(None, feed)[0]
            if last_hidden.ndim == 3:                  # (batch, seq, hidden)
                emb = last_hidden[:, 0].astype(np.float32)          # CLS pooling
            elif last_hidden.ndim == 2:                # (batch, hidden) — already pooled
                emb = last_hidden.astype(np.float32)
            else:
                raise RuntimeError(f"unexpected embedding shape {last_hidden.shape}")
            if normalize_embeddings:
                emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
            out.append(emb)
        return out[0][0] if single else np.vstack(out)

_embedder = None

def get_embedder() -> BgeM3Int8:
    global _embedder
    if _embedder is None:
        _embedder = BgeM3Int8()
    return _embedder