# indexer.py
import pymupdf as fitz
import hashlib
from pathlib import Path
from sqlite_vec import serialize_float32
from encoder import get_embedder as _get_embedder
from db import connect

CHUNK_CHARS = 1000
OVERLAP     = 100
HEADER_FOOTER_PCT = 0.07
MIN_CHUNK_CHARS = 80

def chunks(text: str):
    start = 0
    while start < len(text):
        yield text[start:start + CHUNK_CHARS]
        start += CHUNK_CHARS - OVERLAP

def chunk_hash(text: str) -> str:
    return hashlib.sha1(" ".join(text.lower().split()).encode()).hexdigest()

def extract_pdf(path):
    pages = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc):
            ph = page.rect.height
            parts = []
            for x0, y0, x1, y1, text, _, block_type in page.get_text("blocks"):
                if block_type != 0:
                    continue
                if y1 < ph * HEADER_FOOTER_PCT:
                    continue
                if y0 > ph * (1 - HEADER_FOOTER_PCT):
                    continue
                t = text.strip()
                if t:
                    parts.append(t)
            if parts:
                pages.append((i + 1, "\n\n".join(parts)))
    return pages

def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def index_pdf(path: Path, conn) -> bool:
    """Returns True if (re)indexed, False if unchanged."""
    rel = str(path.resolve())                      # ← restored
    st  = path.stat()

    row = conn.execute(
        "SELECT content_hash, mtime, size FROM files WHERE path = ?", (rel,)
    ).fetchone()

    if row and row[1] == st.st_mtime and row[2] == st.st_size:
        return False                               # fast path, no hashing

    fh = file_hash(path)                           # ← file hash, distinct name
    if row and row[0] == fh:
        return False                               # contents unchanged

    # --- delete old vectors by PK, then old text rows ---
    old_ids = [r[0] for r in conn.execute(
        "SELECT rowid FROM chunks WHERE file_path = ?", (rel,))]
    for rid in old_ids:
        conn.execute("DELETE FROM chunk_embeddings WHERE chunk_rowid = ?", (rid,))
    conn.execute("DELETE FROM chunks WHERE file_path = ?", (rel,))

    # --- extract + chunk + dedupe ---
    pages = extract_pdf(path)
    seen = set()
    flat = []
    for page_no, page_text in pages:
        for ci, c in enumerate(chunks(page_text)):
            if len(c.strip()) < MIN_CHUNK_CHARS:
                continue
            ch = chunk_hash(c)                     # ← distinct name, no shadow
            if ch in seen:
                continue
            seen.add(ch)
            flat.append((page_no, ci, c))

    if not flat:
        conn.execute(
            "INSERT OR REPLACE INTO files(path, mtime, size, content_hash) "
            "VALUES (?,?,?,?)",
            (rel, st.st_mtime, st.st_size, fh))
        conn.commit()
        return True

    # --- batch embed ---
    embs = _get_embedder().encode(
        [t for _, _, t in flat],
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False,
    )

    # --- insert chunks + vectors ---
    for (page_no, ci, text), emb in zip(flat, embs):
        cur = conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES (?,?,?,?)",
            (rel, page_no, ci, text))
        conn.execute(
            "INSERT INTO chunk_embeddings(chunk_rowid, embedding) VALUES (?, ?)",
            (cur.lastrowid, serialize_float32(emb.tolist())))

    conn.execute(
        "INSERT OR REPLACE INTO files(path, mtime, size, content_hash) "
        "VALUES (?,?,?,?)",
        (rel, st.st_mtime, st.st_size, fh))
    conn.commit()
    return True