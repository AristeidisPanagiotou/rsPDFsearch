//! SQLite access and schema, byte-compatible with the Python reference.

use std::path::Path;

use anyhow::Context;
use rusqlite::{Connection, OptionalExtension, ffi::sqlite3_auto_extension};

pub const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS files(
  path TEXT PRIMARY KEY,
  mtime REAL, size INTEGER, content_hash TEXT
);

CREATE TABLE IF NOT EXISTS chunks(
  rowid INTEGER PRIMARY KEY,
  file_path TEXT NOT NULL,
  page INTEGER,
  chunk_idx INTEGER,
  text TEXT NOT NULL,
  ocr INTEGER NOT NULL DEFAULT 0,
  mchunk INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS chunks_by_file ON chunks(file_path);

CREATE VIRTUAL TABLE IF NOT EXISTS chunk_embeddings USING vec0(
  chunk_rowid INTEGER PRIMARY KEY,
  embedding FLOAT[1024]
);

-- Lexical retrieval table (Phase 1): external-content FTS5 over `chunks`,
-- kept in sync by the indexer (mirror insert/delete by rowid). The unicode61
-- tokenizer strips Latin diacritics; Greek diacritics are folded by
-- `normalize_for_fts` when rows are written (and at query-build time), so
-- queries like "ενεργεια" match stored "ενέργεια".
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  text,
  content='chunks',
  content_rowid='rowid',
  tokenize = 'unicode61 remove_diacritics 2'
);

-- Filename search (Phase 5b): ordinary FTS5 over normalized basenames, keyed
-- by `files.rowid` so retrieval can join back to paths. Kept in sync by the
-- indexer (insert on index, delete on remove/prune); backfilled for legacy DBs.
CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
  name,
  tokenize = 'unicode61 remove_diacritics 2'
);

-- Small key/value store for one-time migration flags (e.g. FTS backfill).
CREATE TABLE IF NOT EXISTS meta(
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

-- Semantic query-expansion vocabulary: every distinct corpus token (from
-- chunk text, including expanded filename chunks) embedded with the same
-- embedder as the query, so the closest tokens to a query embedding can be
-- appended to the reranker input (spec §5.4 step 2.5).
CREATE TABLE IF NOT EXISTS token_embeddings(
  rowid INTEGER PRIMARY KEY,
  token TEXT NOT NULL UNIQUE
);
CREATE VIRTUAL TABLE IF NOT EXISTS token_embeddings_vec USING vec0(
  token_rowid INTEGER PRIMARY KEY,
  embedding FLOAT[1024]
);
"#;

/// Register the vec0 extension via sqlite3_auto_extension so that every
/// connection opened afterwards (including the bundled rusqlite SQLite) has
/// `vec0` available. This is the exact pattern used by the sqlite-vec crate's
/// own tests. Registration is process-global, so it happens at most once.
pub fn register_vec0() {
    static REGISTERED: std::sync::Once = std::sync::Once::new();
    // SAFETY: `sqlite3_vec_init` has exactly the signature expected by
    // `sqlite3_auto_extension` — the sqlite3_auto_extension callback:
    // `fn(*mut sqlite3, *mut *mut c_char, *mut c_void) -> c_int`. This is
    // the same registration pattern used by the sqlite-vec crate's own tests.
    REGISTERED.call_once(|| unsafe {
        sqlite3_auto_extension(Some(std::mem::transmute::<
            *const (),
            unsafe extern "C" fn(
                *mut rusqlite::ffi::sqlite3,
                *mut *mut i8,
                *const rusqlite::ffi::sqlite3_api_routines,
            ) -> i32,
        >(sqlite_vec::sqlite3_vec_init as *const ())));
    });
}

/// Open the database and apply the reference connection pragmas.
pub fn connect(db_path: &Path) -> anyhow::Result<Connection> {
    register_vec0();
    let conn = Connection::open(db_path)
        .with_context(|| format!("opening database {}", db_path.display()))?;
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    conn.pragma_update(None, "temp_store", "MEMORY")?;

    // Sanity check that vec0 is registered.
    let v: String = conn
        .query_row("select vec_version()", [], |r| r.get(0))
        .context("sqlite-vec (vec0) not available")?;
    let _ = v;
    Ok(conn)
}

/// Create the tables if missing.
/// Add the `ocr` column to the `chunks` table if missing (legacy databases
/// created before OCR fallback). The SCHEMA create already includes it, so
/// this is a no-op for fresh databases.
pub fn ensure_ocr_column(conn: &Connection) -> anyhow::Result<()> {
    let has: i64 = conn.query_row(
        "SELECT count(*) FROM pragma_table_info('chunks') WHERE name = 'ocr'",
        [],
        |r| r.get(0),
    )?;
    if has == 0 {
        conn.execute_batch("ALTER TABLE chunks ADD COLUMN ocr INTEGER NOT NULL DEFAULT 0")?;
    }
    Ok(())
}

/// Like [`ensure_ocr_column`] but for the `mchunk` column added with the
/// mini-chunk fallback (Phase 6): small documents whose native text is below
/// the normal chunk floor are indexed as dedicated "mini-chunk" rows instead of
/// being sent to OCR.
pub fn ensure_mchunk_column(conn: &Connection) -> anyhow::Result<()> {
    let has: i64 = conn.query_row(
        "SELECT count(*) FROM pragma_table_info('chunks') WHERE name = 'mchunk'",
        [],
        |r| r.get(0),
    )?;
    if has == 0 {
        conn.execute_batch("ALTER TABLE chunks ADD COLUMN mchunk INTEGER NOT NULL DEFAULT 0")?;
    }
    Ok(())
}

pub fn setup_schema(conn: &Connection) -> anyhow::Result<()> {
    conn.execute_batch(SCHEMA).context("creating schema")?;
    ensure_ocr_column(conn).context("adding ocr column")?;
    ensure_mchunk_column(conn).context("adding mchunk column")?;
    Ok(())
}

/// Map a precomposed Greek vowel with tonos/diaeresis to its base letter so the
/// FTS index matches accent-insensitively (unicode61's remove_diacritics only
/// covers Latin scripts).
fn greek_fold(ch: char) -> char {
    match ch {
        'Ά' => 'Α',
        'ά' => 'α',
        'Έ' => 'Ε',
        'έ' => 'ε',
        'Ή' => 'Η',
        'ή' => 'η',
        'Ί' => 'Ι',
        'ί' => 'ι',
        'ΐ' => 'ι',
        'ϊ' => 'ι',
        'Ϊ' => 'Ι',
        'Ό' => 'Ο',
        'ό' => 'ο',
        'Ύ' => 'Υ',
        'ύ' => 'υ',
        'ΰ' => 'υ',
        'ϋ' => 'υ',
        'Ϋ' => 'Υ',
        'Ώ' => 'Ω',
        'ώ' => 'ω',
        other => other,
    }
}

/// Normalize text for indexing in `chunks_fts`: fold Greek diacritics onto
/// base letters. Query terms must go through the same fold (the Phase 2 query
/// builder uses this function).
pub fn normalize_for_fts(s: &str) -> String {
    s.chars().map(greek_fold).collect()
}

/// Populate `chunks_fts` from existing `chunks` rows once (legacy databases
/// created before the FTS5 table existed), applying `normalize_for_fts`.
/// Returns `true` if the backfill ran, `false` otherwise. Backfill is tracked
/// by an explicit flag because external-content FTS5 `count(*)` reflects the
/// content table, not the FTS index.
pub fn ensure_chunks_fts_backfilled(conn: &Connection) -> anyhow::Result<bool> {
    let done = conn
        .query_row(
            "SELECT value FROM meta WHERE key = 'chunks_fts_backfilled'",
            [],
            |r| r.get::<_, String>(0),
        )
        .optional()?;
    if done.is_some() {
        return Ok(false);
    }
    let chunks_total: i64 = conn.query_row("SELECT count(*) FROM chunks", [], |r| r.get(0))?;
    if chunks_total == 0 {
        return Ok(false);
    }
    let rows: Vec<(i64, String)> = {
        let mut stmt = conn.prepare("SELECT rowid, text FROM chunks")?;
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<Result<_, _>>()?
    };
    for (rid, text) in rows {
        conn.execute(
            "INSERT OR REPLACE INTO chunks_fts(rowid, text) VALUES (?1, ?2)",
            rusqlite::params![rid, normalize_for_fts(&text)],
        )?;
    }
    conn.execute(
        "INSERT INTO meta(key, value) VALUES ('chunks_fts_backfilled', '1')",
        [],
    )?;
    Ok(true)
}

/// Normalized filename tokens for `files_fts`: basename without extension,
/// lowercased and accent-folded exactly like chunk text (unicode61 tokenizes
/// `cv_2023` into `cv` + `2023`, so both forms match).
pub fn file_fts_tokens(path: &str) -> String {
    let base = std::path::Path::new(path)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string());
    let stem = match base.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem.to_string(),
        _ => base,
    };
    normalize_for_fts(&stem.to_lowercase())
}

/// Populate `files_fts` from existing `files` rows once (legacy databases
/// created before the filename table existed). Mirrors the `chunks_fts`
/// flag pattern. Returns `true` if the backfill ran.
pub fn ensure_files_fts_backfilled(conn: &Connection) -> anyhow::Result<bool> {
    let done = conn
        .query_row(
            "SELECT value FROM meta WHERE key = 'files_fts_backfilled'",
            [],
            |r| r.get::<_, String>(0),
        )
        .optional()?;
    if done.is_some() {
        return Ok(false);
    }
    let total: i64 = conn.query_row("SELECT count(*) FROM files", [], |r| r.get(0))?;
    if total == 0 {
        return Ok(false);
    }
    let rows: Vec<(i64, String)> = {
        let mut stmt = conn.prepare("SELECT rowid, path FROM files")?;
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<Result<_, _>>()?
    };
    for (rid, path) in rows {
        conn.execute(
            "INSERT OR REPLACE INTO files_fts(rowid, name) VALUES (?1, ?2)",
            rusqlite::params![rid, file_fts_tokens(&path)],
        )?;
    }
    conn.execute(
        "INSERT INTO meta(key, value) VALUES ('files_fts_backfilled', '1')",
        [],
    )?;
    Ok(true)
}

/// Reflect `path` in `files_fts` after its `files` row was written: delete any
/// stale row for that file (rowid may change on reindex) and re-insert the
/// current basename tokens.
pub fn sync_file_fts(conn: &Connection, path: &str) -> anyhow::Result<()> {
    let rowid: Option<i64> = conn
        .query_row("SELECT rowid FROM files WHERE path = ?1", [path], |r| {
            r.get(0)
        })
        .optional()?;
    let Some(rowid) = rowid else {
        return Ok(());
    };
    conn.execute("DELETE FROM files_fts WHERE rowid = ?1", [rowid])?;
    conn.execute(
        "INSERT INTO files_fts(rowid, name) VALUES (?1, ?2)",
        rusqlite::params![rowid, file_fts_tokens(path)],
    )?;
    Ok(())
}

/// Serialize f32 vector as little-endian blob (matches numpy `<f4` tobytes).
pub fn serialize_float32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn file_row(conn: &Connection, path: &str) -> anyhow::Result<Option<(String, f64, i64)>> {
    let mut stmt = conn.prepare("SELECT content_hash, mtime, size FROM files WHERE path = ?1")?;
    let mut rows = stmt.query([path])?;
    let row = rows.next()?;
    match row {
        Some(r) => Ok(Some((r.get(0)?, r.get(1)?, r.get(2)?))),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::params;

    #[test]
    fn vec0_registration_and_schema() {
        let dir = std::env::temp_dir().join(format!("rspdf_db_test_vec0_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("t.db");
        let conn = connect(&db_path).expect("connect");
        setup_schema(&conn).expect("setup_schema");
        // vec0 must be present and usable in the bundled SQLite.
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS _t USING vec0(embedding float[4])",
            [],
        )
        .expect("vec0 table");
        conn.execute(
            "INSERT INTO _t(rowid, embedding) VALUES (1, ?)",
            params![serialize_float32(&[1.0f32, 0.0, 0.0, 0.0])],
        )
        .expect("vec0 insert");
        let k: i64 = conn
            .query_row(
                "SELECT count(*) FROM _t WHERE embedding MATCH ? AND k = 1",
                params![serialize_float32(&[1.0f32, 0.0, 0.0, 0.0])],
                |r| r.get(0),
            )
            .expect("vec0 query");
        assert!(k >= 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_db_without_ocr_column_is_migrated() {
        let dir =
            std::env::temp_dir().join(format!("rspdf_db_test_ocr_mig_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("t.db");
        // Simulate a pre-OCR database: chunks table without the ocr column.
        let conn = connect(&db_path).expect("connect");
        conn.execute_batch(
            "CREATE TABLE chunks(
                rowid INTEGER PRIMARY KEY,
                file_path TEXT NOT NULL,
                page INTEGER,
                chunk_idx INTEGER,
                text TEXT NOT NULL
             );
             CREATE TABLE files(
                path TEXT PRIMARY KEY,
                mtime REAL,
                size INTEGER,
                content_hash TEXT
             );",
        )
        .expect("legacy schema");
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES ('a.pdf', 1, 0, 'hello')",
            [],
        )
        .expect("legacy chunk");

        setup_schema(&conn).expect("setup_schema migrates");

        // The column now exists, defaults to 0, and existing rows read fine.
        let cols: i64 = conn
            .query_row(
                "SELECT count(*) FROM pragma_table_info('chunks') WHERE name = 'ocr'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(cols, 1);
        let flag: i64 = conn
            .query_row(
                "SELECT ocr FROM chunks WHERE file_path = 'a.pdf'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(flag, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fresh_database_has_ocr_column() {
        let dir =
            std::env::temp_dir().join(format!("rspdf_db_test_ocr_fresh_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("t.db");
        let conn = connect(&db_path).expect("connect");
        setup_schema(&conn).expect("setup_schema");
        let cols: i64 = conn
            .query_row(
                "SELECT count(*) FROM pragma_table_info('chunks') WHERE name = 'ocr'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(cols, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fts5_table_created_and_matches_greek_without_accents() {
        let dir = std::env::temp_dir().join(format!("rspdf_db_test_fts_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("t.db");
        let conn = connect(&db_path).expect("connect");
        setup_schema(&conn).expect("setup_schema");

        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES ('a.pdf', 0, 10, 'h')",
            [],
        )
        .expect("insert file");
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES ('a.pdf', 1, 0, 'Η ηλιακή ενέργεια παράγει ρεύμα.')",
            [],
        )
        .expect("insert chunk");
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES ('a.pdf', 1, 1, 'Solar energy production peaks at noon.')",
            [],
        )
        .expect("insert chunk 2");

        assert!(ensure_chunks_fts_backfilled(&conn).expect("backfill"));

        // Backfill is tracked by an explicit meta flag.
        let flag: String = conn
            .query_row(
                "SELECT value FROM meta WHERE key = 'chunks_fts_backfilled'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(flag, "1");

        // Greek matching is accent-insensitive via normalize_for_fts (unicode61
        // only handles Latin diacritics).
        let greek_hit: i64 = conn
            .query_row(
                "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?",
                ["ενεργεια"],
                |r| r.get(0),
            )
            .unwrap();
        assert!(greek_hit >= 1, "Greek accent-folded query should match");

        let greek_accented: i64 = conn
            .query_row(
                "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?",
                [normalize_for_fts("ενέργεια")],
                |r| r.get(0),
            )
            .unwrap();
        assert!(
            greek_accented >= 1,
            "accented query should match after folding"
        );

        let english_hit: i64 = conn
            .query_row(
                "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?",
                ["energy"],
                |r| r.get(0),
            )
            .unwrap();
        assert!(english_hit >= 1, "English query should match");

        // Backfill is idempotent: the second run is a no-op.
        assert!(!ensure_chunks_fts_backfilled(&conn).expect("backfill again"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn files_fts_backfill_populates_and_is_idempotent() {
        let dir =
            std::env::temp_dir().join(format!("rspdf_db_test_filesfts_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("t.db");
        let conn = connect(&db_path).expect("connect");
        setup_schema(&conn).expect("setup_schema");

        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES \
             ('a/CV_2023.pdf', 0, 10, 'h1'), ('b/Report final.pdf', 0, 10, 'h2')",
            [],
        )
        .expect("insert files");

        assert!(ensure_files_fts_backfilled(&conn).expect("backfill"));

        let total: i64 = conn
            .query_row("SELECT count(*) FROM files_fts", [], |r| r.get(0))
            .unwrap();
        assert_eq!(total, 2);

        // Tokens are basename-without-extension, lowercased.
        let name: String = conn
            .query_row("SELECT name FROM files_fts WHERE rowid = 1", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(name, "cv_2023");

        // Backfill is idempotent.
        assert!(!ensure_files_fts_backfilled(&conn).expect("backfill again"));

        // sync_file_fts replaces tokens after a file row is rewritten (e.g. a
        // reindex that changes the basename).
        conn.execute(
            "UPDATE files SET path = 'a/cv_2024.pdf' WHERE path = 'a/CV_2023.pdf'",
            [],
        )
        .unwrap();
        sync_file_fts(&conn, "a/cv_2024.pdf").expect("sync");

        let name: String = conn
            .query_row("SELECT name FROM files_fts WHERE rowid = 1", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(name, "cv_2024");
        let stale: i64 = conn
            .query_row(
                "SELECT count(*) FROM files_fts WHERE name = 'cv_2023'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(stale, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
