# Acceptance helper: print Python reference top-5 for probe queries and
# verify ref_vector.npy vs the live Python encoder on the spec reference sentence.
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\Aris_\Downloads\pdfsearch-demo")
from indexer import _get_embedder  # noqa: E402
from search import search  # noqa: E402

QS = ["ΔΟΥΛΕΙΑ", "σεμινάρια", "μαθηματικά"]

for q in QS:
    for r in search(q, top_files=5):
        print(f"{q}\t{r['path']}\tp.{r['page']}\t{r['distance']:.6f}")

ref = np.load(r"c:\Users\Aris_\Downloads\cline-demo\Projects\rsPDFsearch\ref_vector.npy").astype(np.float32)
sent = "Τα σεμινάρια του ΕΥΔΟΚΙΜΟΥ περιλαμβάνουν θέματα πληροφορικής."
emb = _get_embedder().encode(sent, normalize_embeddings=True).astype(np.float32)
cos = float(np.dot(ref, emb) / (np.linalg.norm(ref) * np.linalg.norm(emb) + 1e-12))
print("REF_COSINE_PY", cos)
np.save(r"c:\Users\Aris_\Downloads\cline-demo\Projects\rsPDFsearch\ref_sentence_py.npy", emb)
