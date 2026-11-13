# db.py
import sqlite3
from pathlib import Path
import sqlite_vec

DB = Path(__file__).parent / "file_index.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS files(
  path TEXT PRIMARY KEY,
  mtime REAL, size INTEGER, content_hash TEXT
);

CREATE TABLE IF NOT EXISTS chunks(
  rowid INTEGER PRIMARY KEY,
  file_path TEXT NOT NULL,
  page INTEGER,
  chunk_idx INTEGER,
  text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_by_file ON chunks(file_path);

CREATE VIRTUAL TABLE IF NOT EXISTS chunk_embeddings USING vec0(
  chunk_rowid INTEGER PRIMARY KEY,
  embedding FLOAT[1024]
);
"""

def connect():
    conn = sqlite3.connect(str(DB))
    conn.enable_load_extension(True)      # ← unlock extension loading
    sqlite_vec.load(conn)                  # registers vec0
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA temp_store=MEMORY")
    return conn

def setup_db():
    conn = connect()
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()