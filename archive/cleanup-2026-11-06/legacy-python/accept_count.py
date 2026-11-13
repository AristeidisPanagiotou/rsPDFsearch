import os
import sqlite3

import sqlite_vec

db = os.environ["PDFSEARCH_DB"]
for suffix in ("", "-wal", "-shm"):
    p = db + suffix
    print(p, os.path.exists(p), os.path.getsize(p) if os.path.exists(p) else "-")

c = sqlite3.connect(db)
c.enable_load_extension(True)
sqlite_vec.load(c)
print("files", c.execute("SELECT COUNT(*) FROM files").fetchone()[0])
print("chunks", c.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
print("emb", c.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0])
print("orphans", c.execute(
    "SELECT COUNT(*) FROM chunk_embeddings WHERE chunk_rowid NOT IN (SELECT rowid FROM chunks)"
).fetchone()[0])
print("tables", [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")])
