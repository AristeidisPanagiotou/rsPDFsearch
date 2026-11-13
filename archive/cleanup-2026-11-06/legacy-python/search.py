# search.py
from sqlite_vec import serialize_float32
from db import connect
from indexer import _get_embedder

def search(query: str, k_chunks: int = 50, top_files: int = 5):
    conn = connect()
        # search.py — fix this
    q_blob = serialize_float32(
        _get_embedder().encode(query,                 # ← was f"query: {query}"
                               normalize_embeddings=True).tolist())

    rows = conn.execute("""
        SELECT c.file_path, c.page, c.text, ce.distance
        FROM chunk_embeddings ce
        JOIN chunks c ON c.rowid = ce.chunk_rowid
        WHERE ce.embedding MATCH ? AND k = ?
        ORDER BY ce.distance
    """, (q_blob, k_chunks)).fetchall()
    conn.close()

    best = {}                              # file_path -> (dist, page, text)
    for path, page, text, dist in rows:
        if path not in best or dist < best[path][0]:
            best[path] = (dist, page, text)

    ranked = sorted(best.items(), key=lambda kv: kv[1][0])[:top_files]
    return [
        {"path": p, "page": pg, "snippet": txt, "distance": d}
        for p, (d, pg, txt) in ranked
    ]