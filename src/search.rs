//! Hybrid retrieval: dense kNN (sqlite-vec) + lexical BM25 (FTS5), fused with
//! Reciprocal Rank Fusion (RRF). Mirrors `search.py` plus spec_rerank.md §3–4.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

use anyhow::Context;
use rusqlite::{Connection, OptionalExtension};

use crate::db::{
    connect, ensure_chunks_fts_backfilled, ensure_files_fts_backfilled, normalize_for_fts,
    serialize_float32, setup_schema,
};
use crate::encoder::Embedder;
use crate::rerank::Scorer;

pub const K_CHUNKS: i64 = 50;
pub const TOP_FILES: usize = 5;
/// Number of candidate files reranked after RRF (spec §5.4).
pub const RERANK_CANDIDATES: usize = 25;
/// RRF k parameter (spec §4, standard default).
pub const RRF_K: f64 = 60.0;

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub path: String,
    pub page: i64,
    pub snippet: String,
    /// Post-phase-2 this holds the RRF fused score (higher = better); older
    /// kNN-only builds used embedding distance (lower = better).
    pub distance: f32,
}

/// One candidate file for reranking: its best-fused chunk text and score.
#[derive(Debug, Clone)]
pub struct Candidate {
    pub path: String,
    pub page: i64,
    /// Text of the file's highest-scoring fused chunk (the reranker document).
    pub text: String,
    /// Fused RRF score of that chunk (higher = better).
    pub fused_score: f64,
}

/// One step in a traced search: name, hot flag, wall time, and detail lines.
#[derive(Debug, Clone)]
pub struct StepTrace {
    pub name: &'static str,
    /// Whether the step produced/consumed data (`false` = skipped or empty).
    pub hot: bool,
    pub elapsed_ms: f32,
    pub lines: Vec<String>,
}

/// Structured, human-readable trace of one search: every pipeline step with
/// its hot flag, timing, and top-k scoring detail. Rendered by the engine
/// into the session log after each search so each step's contribution to the
/// final scores is inspectable.
#[derive(Debug)]
pub struct SearchTrace {
    pub query: String,
    pub steps: Vec<StepTrace>,
}

impl SearchTrace {
    /// Compact multi-line block (one line per step, indented details).
    pub fn fmt_block(&self) -> String {
        let mut out = format!("[search] trace query={:?}\n", self.query);
        for s in &self.steps {
            out.push_str(&format!(
                "  step {}: hot={} {:.1}ms\n",
                s.name, s.hot, s.elapsed_ms
            ));
            for l in &s.lines {
                out.push_str(&format!("      {l}\n"));
            }
        }
        out
    }
}

/// Mutable accumulator used inside the traced search implementations.
struct Tracer<'a> {
    query: &'a str,
    steps: Vec<StepTrace>,
}

impl<'a> Tracer<'a> {
    fn new(query: &'a str) -> Self {
        Self {
            query,
            steps: Vec::new(),
        }
    }

    fn step(&mut self, name: &'static str, hot: bool, elapsed: Instant, lines: Vec<String>) {
        self.steps.push(StepTrace {
            name,
            hot,
            elapsed_ms: elapsed.elapsed().as_secs_f32() * 1000.0,
            lines,
        });
    }

    fn finish(self) -> SearchTrace {
        SearchTrace {
            query: self.query.to_string(),
            steps: self.steps,
        }
    }
}

/// Build an FTS5 MATCH expression from a user query: split into Unicode
/// alphanumeric tokens, fold Greek diacritics (`normalize_for_fts`), lowercase,
/// double-quote each token and OR-join. Quoting avoids FTS syntax errors from
/// punctuation and special characters. Returns `None` when there are no
/// tokens — callers then fall back to dense-only retrieval.
pub fn fts_query(q: &str) -> Option<String> {
    let mut tokens: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in q.chars() {
        if ch.is_alphanumeric() {
            cur.push(ch);
        } else if !cur.is_empty() {
            tokens.push(normalize_for_fts(&cur).to_lowercase());
            cur.clear();
        }
    }
    if !cur.is_empty() {
        tokens.push(normalize_for_fts(&cur).to_lowercase());
    }
    if tokens.is_empty() {
        return None;
    }
    Some(
        tokens
            .iter()
            .map(|t| format!("\"{t}\""))
            .collect::<Vec<_>>()
            .join(" OR "),
    )
}

/// Lexical retrieval: BM25 rank over `chunks_fts` (external content FTS5).
/// Returns `(chunk_rowid, rank)` pairs ordered by rank ascending (rank is
/// BM25, lower = better). Empty when the query has no recognized tokens.
pub fn fts5_search(conn: &Connection, q: &str, limit: i64) -> anyhow::Result<Vec<(i64, f64)>> {
    let Some(query) = fts_query(q) else {
        return Ok(Vec::new());
    };
    let mut stmt = conn.prepare(
        "SELECT rowid, rank
         FROM chunks_fts
         WHERE chunks_fts MATCH ?1
         ORDER BY rank
         LIMIT ?2",
    )?;
    let rows = stmt.query_map(rusqlite::params![query, limit], |r| {
        Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?))
    })?;
    let mut out = Vec::new();
    for row in rows {
        out.push(row?);
    }
    Ok(out)
}

/// Reciprocal Rank Fusion: sum 1/(k + rank + 1) across both ranked lists
/// (spec §4). Rank is 0-based. Higher score = better.
pub fn rrf_fuse(dense: &[(i64, f64)], lexical: &[(i64, f64)], k: f64) -> HashMap<i64, f64> {
    let mut scores: HashMap<i64, f64> = HashMap::new();
    for (rank, (id, _)) in dense.iter().enumerate() {
        *scores.entry(*id).or_default() += 1.0 / (k + rank as f64 + 1.0);
    }
    for (rank, (id, _)) in lexical.iter().enumerate() {
        *scores.entry(*id).or_default() += 1.0 / (k + rank as f64 + 1.0);
    }
    scores
}

pub fn search(
    query: &str,
    db_path: &Path,
    embedder: &mut dyn Embedder,
    k_chunks: i64,
    top_files: usize,
) -> anyhow::Result<Vec<SearchResult>> {
    let conn = connect(db_path)?;
    setup_schema(&conn)?;
    ensure_chunks_fts_backfilled(&conn)?;

    let (fused, _) = hybrid_fused(&conn, embedder, query, k_chunks)?;
    let candidates = fetch_candidates_with_filename_fallback(&conn, &fused, query, top_files)?;
    Ok(candidates
        .into_iter()
        .map(|c| SearchResult {
            path: c.path,
            page: c.page,
            snippet: c.text,
            distance: c.fused_score as f32,
        })
        .collect())
}

/// kNN-only baseline (no FTS5, no RRF): order by dense distance, best chunk
/// per file. Used by the Phase-5 acceptance harness to measure the reranker's
/// top-5 improvement (spec_rerank.md §7.D). `distance` holds the dense cosine
/// distance (lower = better); files are ordered by similarity (`1 - distance`).
pub fn search_dense_only(
    query: &str,
    db_path: &Path,
    embedder: &mut dyn Embedder,
    k_chunks: i64,
    top_files: usize,
) -> anyhow::Result<Vec<SearchResult>> {
    let conn = connect(db_path)?;
    setup_schema(&conn)?;
    ensure_chunks_fts_backfilled(&conn)?;

    let q = embed_query(embedder, query)?;
    let q_blob = serialize_float32(&q);
    let mut stmt = conn.prepare(
        "SELECT ce.chunk_rowid, ce.distance
         FROM chunk_embeddings ce
         WHERE ce.embedding MATCH ?1 AND k = ?2
         ORDER BY ce.distance",
    )?;
    let dense: Vec<(i64, f64)> = stmt
        .query_map(rusqlite::params![q_blob, k_chunks], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?))
        })?
        .collect::<Result<_, _>>()?;

    // Higher = better for `fetch_candidates`; cosine distance -> similarity.
    let fused: HashMap<i64, f64> = dense
        .into_iter()
        .map(|(id, dist)| (id, 1.0 - dist))
        .collect();
    let candidates = fetch_candidates(&conn, &fused, top_files)?;
    Ok(candidates
        .into_iter()
        .map(|c| SearchResult {
            path: c.path,
            page: c.page,
            snippet: c.text,
            distance: c.fused_score as f32,
        })
        .collect())
}

/// Embed one query string; shared by all search entry points.
fn embed_query(embedder: &mut dyn Embedder, query: &str) -> anyhow::Result<Vec<f32>> {
    embedder
        .embed(&[query.to_string()])
        .context("embedding query")?
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("embedder returned no vectors"))
}

/// Dense kNN + lexical FTS5 retrieval, fused at chunk level via RRF. Returns
/// a map from `chunks.rowid` to its fused score.
/// Score assigned to synthetic filename-match candidates (Phase 5b filename
/// search). Filename matches form a fallback tier below all chunk-backed
/// content evidence (see [`fetch_candidates_with_filename_fallback`]), so the
/// exact value does not interact with RRF scores.
pub const NAME_MATCH_BONUS: f64 = 0.05;

/// Files whose basename tokens match `query` (BM25 order). Uses the dedicated
/// `files_fts` table kept in sync by the indexer; empty when the query has no
/// tokens.
fn filename_fts_search(conn: &Connection, query: &str) -> anyhow::Result<Vec<String>> {
    let Some(q) = fts_query(query) else {
        return Ok(Vec::new());
    };
    let mut stmt = conn.prepare(
        "SELECT files.path
         FROM files_fts JOIN files ON files.rowid = files_fts.rowid
         WHERE files_fts MATCH ?1
         ORDER BY bm25(files_fts)",
    )?;
    let rows = stmt.query_map([q], |r| r.get::<_, String>(0))?;
    rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
}

fn hybrid_fused(
    conn: &Connection,
    embedder: &mut dyn Embedder,
    query: &str,
    k_chunks: i64,
) -> anyhow::Result<(HashMap<i64, f64>, Vec<u8>)> {
    let q = embed_query(embedder, query)?;
    let q_blob = serialize_float32(&q);
    ensure_token_embeddings_backfilled(conn, embedder)?;

    // Dense kNN over chunks (chunk-level, not file-level). sqlite-vec 0.1.9
    // rejects combining the `k = ?` hint with a `LIMIT` clause, so the kNN
    // cap is expressed only via `k = ?` (spec §7).
    let mut stmt = conn.prepare(
        "SELECT ce.chunk_rowid, ce.distance
         FROM chunk_embeddings ce
         WHERE ce.embedding MATCH ?1 AND k = ?2
         ORDER BY ce.distance",
    )?;
    let dense: Vec<(i64, f64)> = stmt
        .query_map(rusqlite::params![q_blob, k_chunks], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?))
        })?
        .collect::<Result<_, _>>()?;

    // Lexical BM25 (skipped internally when the query has no tokens).
    let lexical = fts5_search(conn, query, k_chunks)?;

    // Filename matching is handled as a fallback tier by
    // `fetch_candidates_with_filename_fallback`; content evidence alone decides
    // the fused ordering here.
    Ok((rrf_fuse(&dense, &lexical, RRF_K), q_blob))
}

/// Aggregate fused chunk scores per file, keep each file's best chunk, sort by
/// fused score descending, and truncate to `max_candidates`.
fn fetch_candidates(
    conn: &Connection,
    fused: &HashMap<i64, f64>,
    max_candidates: usize,
) -> anyhow::Result<Vec<Candidate>> {
    if fused.is_empty() {
        return Ok(Vec::new());
    }
    let ids: Vec<i64> = fused.keys().copied().collect();
    let placeholders = vec!["?"; ids.len()].join(",");
    let sql =
        format!("SELECT rowid, file_path, page, text FROM chunks WHERE rowid IN ({placeholders})");
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(rusqlite::params_from_iter(ids.iter()), |r| {
        Ok((
            r.get::<_, i64>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, i64>(2)?,
            r.get::<_, String>(3)?,
        ))
    })?;

    let mut best: HashMap<String, (f64, Candidate)> = HashMap::new();
    for row in rows {
        let (rowid, path, page, text) = row?;
        let score = fused[&rowid];
        let cand = Candidate {
            path: path.clone(),
            page,
            text,
            fused_score: score,
        };
        match best.get_mut(&path) {
            Some(existing) if score > existing.0 => {
                existing.0 = score;
                existing.1 = cand;
            }
            None => {
                best.insert(path, (score, cand));
            }
            _ => {}
        }
    }

    let mut ranked: Vec<Candidate> = best.into_values().map(|(_, c)| c).collect();
    ranked.sort_unstable_by(|a, b| b.fused_score.total_cmp(&a.fused_score));
    ranked.truncate(max_candidates);
    Ok(ranked)
}

/// Snippet shown for a filename-only hit (a file whose basename matched but
/// which contributed no chunk — e.g. a scanned PDF with no extractable text).
pub use crate::names::FILENAME_MATCH_SNIPPET_PREFIX;

fn filename_match_snippet(path: &str) -> String {
    format!(
        "{FILENAME_MATCH_SNIPPET_PREFIX} {}",
        crate::db::file_fts_tokens(path)
    )
}

/// `fetch_candidates` plus a filename-match fallback: any file whose basename
/// matches the query but is **not** already represented among the chunk-backed
/// candidates gets a synthetic candidate (page 1, `[filename match]` snippet,
/// score = `NAME_MATCH_BONUS`). This guarantees a filename hit surfaces even
/// when the PDF has no extractable chunks (scanned/short documents), which
/// would otherwise be invisible to the hybrid pipeline because there is no
/// chunk rowid to boost.
///
/// Filename matches are a *fallback tier*: they are appended strictly below
/// every chunk-backed candidate, so they can never outrank real content
/// evidence (a filename whose only connection to the query is a substring
/// inside another token never matches at all — FTS5 quoted-token matching).
fn fetch_candidates_with_filename_fallback(
    conn: &Connection,
    fused: &HashMap<i64, f64>,
    query: &str,
    max_candidates: usize,
) -> anyhow::Result<Vec<Candidate>> {
    let mut candidates = fetch_candidates(conn, fused, max_candidates)?;

    ensure_files_fts_backfilled(conn)?;
    let names = filename_fts_search(conn, query)?;
    if names.is_empty() {
        return Ok(candidates);
    }

    let mut present: HashSet<String> = candidates.iter().map(|c| c.path.clone()).collect();
    let mut fallback: Vec<Candidate> = Vec::new();
    for path in names {
        if !present.insert(path.clone()) {
            continue;
        }
        let snippet = filename_match_snippet(&path);
        fallback.push(Candidate {
            path,
            page: 1,
            text: snippet,
            fused_score: NAME_MATCH_BONUS,
        });
    }
    candidates.extend(fallback);
    candidates.truncate(max_candidates);
    Ok(candidates)
}

/// Top `max_candidates` unique files by fused score, ready for reranking
/// (spec §5.4 step 1).
fn query_tokens(s: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            cur.push(ch);
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
        .into_iter()
        .map(|t| normalize_for_fts(&t.to_lowercase()))
        .collect()
}

/// High-frequency / frame words never mined into a semantic expansion, plus
/// synthetic-filename markers that would otherwise leak from every filename
/// chunk (e.g. `[filename match]`).
const EXPANSION_STOPWORDS: &[&str] = &[
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "with", "at", "by", "from", "is",
    "are", "was", "were", "this", "that", "these", "those", "it", "its", "as", "be", "been", "not",
    "no", "if", "then", "than", "so", "but", "do", "does", "did", "has", "have", "had", "will",
    "would", "can", "could", "may", "might", "must", "shall", "should", "about", "into", "over",
    "under", "again", "once", "here", "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "only", "own", "same", "too", "very",
    "just", "now", "de", "la", "le", "les", "du", "des", "un", "une", "et", "ou", "au", "aux",
    "en", "à", "d", "il", "elle", "ils", "elles", "ce", "cette", "ces", "qui", "que", "quoi",
    "dont", "où", "pour", "sur", "sous", "avec", "sans", "dans", "par", "comme", "mais", "plus",
    "moins", "très", "aussi", "est", "sont", "sera", "être", "avoir", "fait", "faire", "non",
    "oui", "bien", "mal", "st", "nd", "rd", "th", "filename", "match", "page", "pdf", "translit",
    "jpg", "png", "docx", "pptx", "img", "image", "scan", "scanned", "copy", "copie", "annexe",
    "annex", "document", "fichier", "file", "name", "nom", "title", "titre", "numero", "number",
    "date", "dates", "bureau", "testdata", "photos",
];

/// How many token-space neighbors feed the semantic expansion (spec §5.4 step
/// 2.5). The embedder's multilingual token space maps a query like `ID` onto
/// the corpus tokens that best express its semantics (e.g. `taytoteta`),
/// which the reranker can then actually read. No lookup tables, no language
/// assumptions — the bridge is the model's own knowledge.
const EXPANSION_TOKEN_K: i64 = 8;
const EXPANSION_MAX_TERMS: usize = 8;
const EXPANSION_MAX_CHARS: usize = 120;

/// Populate `token_embeddings` from every distinct corpus token once (legacy
/// databases created before the table existed). The token vocabulary comes
/// from all chunk text — including the expanded filename chunks, so Greek
/// transliteration variants are already present. Returns `true` if the
/// backfill ran. Tracks completion in `meta`; an empty corpus is retried on
/// the next search instead of being flagged done.
pub(crate) fn ensure_token_embeddings_backfilled(
    conn: &Connection,
    embedder: &mut dyn Embedder,
) -> anyhow::Result<bool> {
    let done = conn
        .query_row(
            "SELECT value FROM meta WHERE key = 'token_embeddings_backfilled'",
            [],
            |r| r.get::<_, String>(0),
        )
        .optional()?;
    if done.is_some() {
        return Ok(false);
    }
    let mut tokens: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    {
        let mut stmt = conn.prepare("SELECT text FROM chunks")?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        for row in rows {
            let text = row?;
            for tok in query_tokens(&text) {
                if tok.chars().count() < 3 || tok.chars().all(|ch| ch.is_ascii_digit()) {
                    continue;
                }
                tokens.insert(tok);
            }
        }
    }
    let tokens: Vec<String> = tokens.into_iter().collect();
    if tokens.is_empty() {
        return Ok(false);
    }
    let mut insert_token = conn.prepare("INSERT INTO token_embeddings(token) VALUES (?1)")?;
    let mut insert_vec =
        conn.prepare("INSERT INTO token_embeddings_vec(token_rowid, embedding) VALUES (?1, ?2)")?;
    const TOKEN_BATCH: usize = 128;
    for batch in tokens.chunks(TOKEN_BATCH) {
        let embs = embedder.embed_tokens(batch)?;
        if embs.len() != batch.len() {
            anyhow::bail!(
                "embedder returned {} vectors for {} tokens",
                embs.len(),
                batch.len()
            );
        }
        for (tok, emb) in batch.iter().zip(embs.iter()) {
            insert_token.execute(rusqlite::params![tok])?;
            let rid = conn.last_insert_rowid();
            insert_vec.execute(rusqlite::params![rid, serialize_float32(emb)])?;
        }
    }
    conn.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES ('token_embeddings_backfilled', '1')",
        [],
    )?;
    // The parallel ORT sessions opened for this backfill are one-off resources;
    // evict them now so they do not stay resident for the rest of the process
    // lifetime (the popup keeps the embedding model loaded for search).
    embedder.evict_transient_resources();
    Ok(true)
}

/// Semantic query expansion (§5.4, step 2.5): the cross-encoder scores text
/// pairs, so an acronym or cross-lingual query (`ID` vs `Ταυτότητα`) shares no
/// token with the right document and ranks it below unrelated content. The
/// dense space already knows the match, so we materialize that knowledge as
/// text: retrieve the corpus tokens whose embeddings are closest to the query
/// embedding and append them to the reranker input. General by construction —
/// the embedder itself selects the bridge for any acronym / paraphrase /
/// cross-lingual case. Retrieval and candidate order are untouched; only the
/// reranker's query string changes. Returns the enriched query plus trace
/// detail lines.
fn semantic_query_expansion(
    conn: &Connection,
    q_blob: &[u8],
    query: &str,
) -> anyhow::Result<(String, Vec<String>)> {
    // Always-on. A per-query "candidates already share tokens" shortcut made
    // the same query sometimes expand and sometimes not, because the leading
    // fused candidate could change with equal-score tie order. That produced
    // non-reproducible rankings. Every search now runs the full pipeline.
    let mut stmt = conn.prepare(
        "SELECT te.token, tev.distance
         FROM token_embeddings_vec tev
         JOIN token_embeddings te ON te.rowid = tev.token_rowid
         WHERE tev.embedding MATCH ?1 AND k = ?2
         ORDER BY tev.distance",
    )?;
    let rows = stmt.query_map(rusqlite::params![q_blob, EXPANSION_TOKEN_K], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
    })?;
    let query_tokens_set: HashSet<String> = query_tokens(query).into_iter().collect();
    let mut extra = String::new();
    let mut lines = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for row in rows {
        let (token, distance) = row?;
        if !seen.insert(token.clone()) {
            continue;
        }
        if query_tokens_set.contains(&token) {
            continue;
        }
        if token.chars().count() < 3 || token.chars().all(|ch| ch.is_ascii_digit()) {
            continue;
        }
        if EXPANSION_STOPWORDS.contains(&token.as_str()) {
            continue;
        }
        let added = token.chars().count();
        if extra.chars().count() + added > EXPANSION_MAX_CHARS {
            break;
        }
        if !extra.is_empty() {
            extra.push(' ');
        }
        extra.push_str(&token);
        lines.push(format!("+ {token} (distance={distance:.4})"));
        if lines.len() >= EXPANSION_MAX_TERMS {
            break;
        }
    }
    if extra.is_empty() {
        return Ok((query.to_string(), vec!["(no semantic tokens)".to_string()]));
    }
    lines.insert(0, format!("tokens: k={EXPANSION_TOKEN_K}"));
    Ok((format!("{query} {extra}"), lines))
}

/// Top `max_candidates` unique files by fused score, ready for reranking
/// (spec §5.4 step 1).
pub fn fused_candidates(
    query: &str,
    db_path: &Path,
    embedder: &mut dyn Embedder,
    k_chunks: i64,
    max_candidates: usize,
) -> anyhow::Result<Vec<Candidate>> {
    let conn = connect(db_path)?;
    setup_schema(&conn)?;
    ensure_chunks_fts_backfilled(&conn)?;
    let (fused, _) = hybrid_fused(&conn, embedder, query, k_chunks)?;
    fetch_candidates_with_filename_fallback(&conn, &fused, query, max_candidates)
}

/// Hybrid retrieval followed by multilingual cross-encoder reranking: dense +
/// FTS5 + RRF first, then the scorer's relevance signal alone determines the
/// final order (scores are NOT blended with RRF, spec §5.4).
pub fn search_reranked(
    query: &str,
    db_path: &Path,
    embedder: &mut dyn Embedder,
    scorer: &mut dyn Scorer,
    k_chunks: i64,
    max_candidates: usize,
    top_files: usize,
) -> anyhow::Result<Vec<SearchResult>> {
    let conn = connect(db_path)?;
    setup_schema(&conn)?;
    ensure_chunks_fts_backfilled(&conn)?;
    let (fused, q_blob) = hybrid_fused(&conn, embedder, query, k_chunks)?;
    let candidates = fetch_candidates_with_filename_fallback(&conn, &fused, query, max_candidates)?;

    // Truncate each candidate document near the model's token window before
    // scoring (spec §5.3); keep the full text in the result snippet.
    let docs: Vec<String> = candidates
        .iter()
        .map(|c| crate::rerank::truncate_for_rerank(&c.text, crate::rerank::CANDIDATE_TEXT_LIMIT))
        .collect();
    let (enriched, _expansion_lines) = semantic_query_expansion(&conn, &q_blob, query)?;
    let scores = scorer.score_pairs(&enriched, &docs)?;
    if scores.len() != candidates.len() {
        anyhow::bail!(
            "scorer returned {} scores for {} candidates",
            scores.len(),
            candidates.len()
        );
    }

    let mut ranked: Vec<(f32, Candidate)> = candidates
        .into_iter()
        .zip(scores)
        .map(|(c, s)| (s, c))
        .collect();
    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    Ok(ranked
        .into_iter()
        .take(top_files)
        .map(|(s, c)| SearchResult {
            path: c.path,
            page: c.page,
            snippet: c.text,
            distance: s,
        })
        .collect())
}

// (cfg(test) gate moved to the tests module below)
/// Hybrid retrieval with a full step trace (dense → lexical → RRF → file
/// aggregation → filename fallback). Same results as [`search`], plus the
/// trace for the session log / `--trace`.
pub fn search_traced(
    query: &str,
    db_path: &Path,
    embedder: &mut dyn Embedder,
    k_chunks: i64,
    top_files: usize,
) -> anyhow::Result<(Vec<SearchResult>, SearchTrace)> {
    let t0 = Instant::now();
    let conn = connect(db_path)?;
    setup_schema(&conn)?;
    ensure_chunks_fts_backfilled(&conn)?;

    let mut tr = Tracer::new(query);
    let (fused, _) = hybrid_fused_traced(&conn, embedder, query, k_chunks, &mut tr)?;
    let candidates = fetch_candidates_with_filename_fallback_traced(
        &conn,
        &fused,
        query,
        top_files,
        Some(&mut tr),
    )?;
    tr.step(
        "finalize",
        true,
        t0,
        vec![format!("{} result(s)", candidates.len())],
    );
    let results = candidates
        .into_iter()
        .map(|c| SearchResult {
            path: c.path,
            page: c.page,
            snippet: c.text,
            distance: c.fused_score as f32,
        })
        .collect();
    Ok((results, tr.finish()))
}

/// `hybrid_fused` plus per-step tracing: the dense and lexical hit lists and
/// the exact RRF contribution math for the top fused chunks.
fn hybrid_fused_traced(
    conn: &Connection,
    embedder: &mut dyn Embedder,
    query: &str,
    k_chunks: i64,
    tr: &mut Tracer,
) -> anyhow::Result<(HashMap<i64, f64>, Vec<u8>)> {
    let q = embed_query(embedder, query)?;
    let q_blob = serialize_float32(&q);
    // Token-embedding backfill (lazy fallback for DBs indexed before this
    // feature) runs here; it is excluded from the dense-kNN timing below so
    // the step reports the actual kNN cost. Fresh DBs backfill at index time.
    ensure_token_embeddings_backfilled(conn, embedder)?;
    let t0 = Instant::now();

    // Dense kNN over chunks (chunk-level, not file-level). sqlite-vec 0.1.9
    // rejects combining the `k = ?` hint with a `LIMIT` clause, so the kNN
    // cap is expressed only via `k = ?` (spec §7).
    let mut stmt = conn.prepare(
        "SELECT ce.chunk_rowid, ce.distance
         FROM chunk_embeddings ce
         WHERE ce.embedding MATCH ?1 AND k = ?2
         ORDER BY ce.distance",
    )?;
    let dense: Vec<(i64, f64)> = stmt
        .query_map(rusqlite::params![q_blob, k_chunks], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?))
        })?
        .collect::<Result<_, _>>()?;
    let dense_lines: Vec<String> = dense
        .iter()
        .take(10)
        .enumerate()
        .map(|(i, (rid, d))| format!("#{i} chunk={rid} distance={d:.4} similarity={:.4}", 1.0 - d))
        .collect();
    tr.step(
        "dense kNN",
        !dense.is_empty(),
        t0,
        if dense_lines.is_empty() {
            vec!["(no rows)".to_string()]
        } else {
            dense_lines
        },
    );

    let t1 = Instant::now();
    let lexical = fts5_search(conn, query, k_chunks)?;
    let lex_lines: Vec<String> = lexical
        .iter()
        .take(10)
        .enumerate()
        .map(|(i, (rid, r))| format!("#{i} chunk={rid} bm25={r:.4}"))
        .collect();
    let lex_note = if !lexical.is_empty() {
        lex_lines
    } else if fts_query(query).is_none() {
        vec!["(no tokens in query — step skipped)".to_string()]
    } else {
        vec!["(no lexical hits)".to_string()]
    };
    tr.step("lexical FTS5", !lexical.is_empty(), t1, lex_note);

    let t2 = Instant::now();
    let fused = rrf_fuse(&dense, &lexical, RRF_K);
    let mut contrib: HashMap<i64, (Option<usize>, Option<usize>)> = HashMap::new();
    for (rank, (id, _)) in dense.iter().enumerate() {
        contrib.entry(*id).or_default().0 = Some(rank);
    }
    for (rank, (id, _)) in lexical.iter().enumerate() {
        contrib.entry(*id).or_default().1 = Some(rank);
    }
    let mut sorted: Vec<(i64, f64)> = fused.iter().map(|(k, v)| (*k, *v)).collect();
    sorted.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let rrf_lines: Vec<String> = sorted
        .iter()
        .take(12)
        .enumerate()
        .map(|(pos, (rid, score))| {
            let (d, l) = contrib[rid];
            let d_part = d
                .map(|r| {
                    let denom = RRF_K + r as f64 + 1.0;
                    format!("d=r{r}(1/{denom:.0}={:.5}", 1.0 / denom)
                })
                .unwrap_or_default();
            let l_part = l
                .map(|r| {
                    let denom = RRF_K + r as f64 + 1.0;
                    format!("l=r{r}(1/{denom:.0}={:.5}", 1.0 / denom)
                })
                .unwrap_or_default();
            let parts = match (d.is_some(), l.is_some()) {
                (true, true) => format!("{d_part}+{l_part}"),
                (true, false) => d_part,
                (false, true) => l_part,
                (false, false) => "(no contributions)".to_string(),
            };
            format!("#{pos} chunk={rid} {parts} = {score:.5}")
        })
        .collect();
    tr.step(
        "RRF fusion",
        !fused.is_empty(),
        t2,
        if rrf_lines.is_empty() {
            vec!["(no fused chunks)".to_string()]
        } else {
            rrf_lines
        },
    );
    Ok((fused, q_blob))
}

/// `fetch_candidates_with_filename_fallback` plus a trace step describing the
/// filename-match fallback work (matches found, files added with the bonus).
fn fetch_candidates_with_filename_fallback_traced(
    conn: &Connection,
    fused: &HashMap<i64, f64>,
    query: &str,
    max_candidates: usize,
    tr: Option<&mut Tracer>,
) -> anyhow::Result<Vec<Candidate>> {
    let t0 = Instant::now();
    let mut candidates = fetch_candidates(conn, fused, max_candidates)?;
    ensure_files_fts_backfilled(conn)?;
    let names = filename_fts_search(conn, query)?;
    let mut fb_lines = Vec::new();
    if !names.is_empty() {
        let mut present: HashSet<String> = candidates.iter().map(|c| c.path.clone()).collect();
        let mut fallback: Vec<Candidate> = Vec::new();
        for path in names {
            if !present.insert(path.clone()) {
                continue;
            }
            let snippet = filename_match_snippet(&path);
            fallback.push(Candidate {
                path,
                page: 1,
                text: snippet,
                fused_score: NAME_MATCH_BONUS,
            });
        }
        for c in &fallback {
            fb_lines.push(format!("+ {} (+{NAME_MATCH_BONUS})", c.path));
        }
        candidates.extend(fallback);
        candidates.truncate(max_candidates);
    }
    if let Some(t) = tr {
        t.step(
            "filename fallback",
            !fb_lines.is_empty(),
            t0,
            if fb_lines.is_empty() {
                vec!["(no name matches)".to_string()]
            } else {
                fb_lines
            },
        );
    }
    Ok(candidates)
}

/// Reranked search with full step tracing. Filename matches are ordinary
/// candidates (the indexer stores a standalone expanded filename chunk
/// per file), so the final order is the reranker score alone — no post-hoc
/// filename tier, budget, or displacement. Trace steps report the rerank
/// candidates in true rank order (descending score).
pub fn search_reranked_traced(
    query: &str,
    db_path: &Path,
    embedder: &mut dyn Embedder,
    scorer: &mut dyn Scorer,
    k_chunks: i64,
    max_candidates: usize,
    top_files: usize,
) -> anyhow::Result<(Vec<SearchResult>, SearchTrace)> {
    let t0 = Instant::now();
    let conn = connect(db_path)?;
    setup_schema(&conn)?;
    ensure_chunks_fts_backfilled(&conn)?;

    let mut tr = Tracer::new(query);
    let (fused, q_blob) = hybrid_fused_traced(&conn, embedder, query, k_chunks, &mut tr)?;
    let candidates = fetch_candidates_with_filename_fallback_traced(
        &conn,
        &fused,
        query,
        max_candidates,
        Some(&mut tr),
    )?;

    let docs: Vec<String> = candidates
        .iter()
        .map(|c| crate::rerank::truncate_for_rerank(&c.text, crate::rerank::CANDIDATE_TEXT_LIMIT))
        .collect();
    let t_exp = Instant::now();
    let (enriched, expansion_lines) = semantic_query_expansion(&conn, &q_blob, query)?;
    // The step is always online: it ran for this query, whether or not token
    // mining found bridge terms. A false trace here would imply a skipped step.
    tr.step("semantic query expansion", true, t_exp, expansion_lines);

    let t1 = Instant::now();
    let scores = scorer.score_pairs(&enriched, &docs)?;
    if scores.len() != candidates.len() {
        anyhow::bail!(
            "scorer returned {} scores for {} candidates",
            scores.len(),
            candidates.len()
        );
    }
    let rank_lines: Vec<String> = candidates
        .iter()
        .enumerate()
        .take(10)
        .map(|(i, c)| {
            format!(
                "fetch #{} · {} · {} chars",
                i,
                c.path,
                c.text.chars().count()
            )
        })
        .collect();
    tr.step("cross-encoder rerank", true, t1, rank_lines);

    let mut ranked: Vec<(f32, Candidate)> = candidates
        .into_iter()
        .zip(scores)
        .map(|(c, s)| (s, c))
        .collect();
    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    // Trace the reranked candidates in true rank order (descending score), so
    // the listed position reflects final placement rather than fetch order.
    let score_lines: Vec<String> = ranked
        .iter()
        .enumerate()
        .take(10)
        .map(|(i, (s, c))| {
            format!(
                "#{i} {} · {} chars → {s:.4}",
                c.path,
                c.text.chars().count()
            )
        })
        .collect();
    tr.step("rerank order", true, t1, score_lines);

    // Filename chunks are ordinary candidates (see the indexer's standalone
    // filename chunk): no post-hoc tier, budget, or displacement is needed.
    // Final order is the reranker score alone.
    let kept: Vec<SearchResult> = ranked
        .into_iter()
        .take(top_files)
        .map(|(s, c)| SearchResult {
            path: c.path,
            page: c.page,
            snippet: c.text,
            distance: s,
        })
        .collect();

    tr.step(
        "finalize",
        true,
        t0,
        vec![format!("{} result(s) after rerank", kept.len())],
    );
    Ok((kept, tr.finish()))
}

#[cfg(test)]
mod tests {
    #[test]
    fn trace_reports_step_hot_flags_and_rrf_math() {
        let (db_path, conn) = temp_db("trace_math");
        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES \
             ('a.pdf', 0, 10, 'h1'), ('b.pdf', 0, 10, 'h2')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES \
             ('a.pdf', 1, 0, 'Soil chemistry report.'), \
             ('b.pdf', 1, 0, 'Government identity card ID number.')",
            [],
        )
        .unwrap();
        let mut q = vec![0.0f32; 1024];
        q[0] = 1.0;
        let mut a = vec![0.0f32; 1024];
        a[0] = 1.0;
        let mut b = vec![0.0f32; 1024];
        b[0] = 0.9;
        conn.execute(
            "INSERT INTO chunk_embeddings(chunk_rowid, embedding) VALUES (1, ?1), (2, ?2)",
            rusqlite::params![serialize_float32(&a), serialize_float32(&b)],
        )
        .unwrap();
        assert!(ensure_chunks_fts_backfilled(&conn).expect("backfill"));
        drop(conn);

        struct FixedEmbedder(Vec<f32>);
        impl Embedder for FixedEmbedder {
            fn embed(&mut self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
                Ok(texts.iter().map(|_| self.0.clone()).collect())
            }
        }
        let mut ed = FixedEmbedder(q);
        let (results, trace) =
            search_traced("ID", &db_path, &mut ed, K_CHUNKS, 5).expect("traced search");
        assert_eq!(results.len(), 2, "both chunks must surface");
        let block = trace.fmt_block();
        assert!(block.contains("dense kNN"), "{block}");
        assert!(block.contains("lexical FTS5"), "{block}");
        assert!(block.contains("RRF fusion"), "{block}");
        assert!(block.contains("1/61"), "{block}");
        assert!(block.contains("d=r0"), "{block}");
        assert!(block.contains("l=r0"), "{block}");
    }

    #[test]
    fn reranked_trace_lists_candidates_by_rerank_score_desc() {
        let (db_path, conn) = temp_db("fname_rerank_order");
        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES \
             ('report.pdf', 0, 10, 'h1'), ('cv_2023.pdf', 0, 10, 'h2'), \
             ('xstats.pdf', 0, 10, 'h3'), ('identity_card.pdf', 0, 10, 'h4')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES \
             ('report.pdf', 1, 0, 'Statistical survival analysis for clinical trials.'), \
             ('cv_2023.pdf', 2, 0, 'Soil chemistry and pH levels.'), \
             ('xstats.pdf', 3, 0, 'x-market analysis report.'), \
             ('identity_card.pdf', 2, 0, 'The holder signature lines are scanned here.')",
            [],
        )
        .unwrap();
        let mut rep = vec![0.0f32; 1024];
        rep[0] = 1.0;
        let mut cv = vec![0.0f32; 1024];
        cv[0] = 0.8;
        let mut x = vec![0.0f32; 1024];
        x[0] = 0.9;
        let mut id = vec![0.0f32; 1024];
        id[0] = 0.95;
        conn.execute(
            "INSERT INTO chunk_embeddings(chunk_rowid, embedding) VALUES \
             (1, ?1), (2, ?2), (3, ?3), (4, ?4)",
            rusqlite::params![
                serialize_float32(&rep),
                serialize_float32(&cv),
                serialize_float32(&x),
                serialize_float32(&id)
            ],
        )
        .unwrap();
        assert!(ensure_chunks_fts_backfilled(&conn).expect("backfill"));
        drop(conn);

        // Deterministic scorer: content order report > cv > xstats > identity.
        struct PathScorer;
        impl crate::rerank::Scorer for PathScorer {
            fn score_pairs(&mut self, _q: &str, docs: &[String]) -> anyhow::Result<Vec<f32>> {
                Ok(docs
                    .iter()
                    .map(|d| {
                        if d.contains("Statistical") {
                            0.99
                        } else if d.contains("Soil") {
                            0.90
                        } else if d.contains("x-market") {
                            0.80
                        } else {
                            0.10
                        }
                    })
                    .collect())
            }
        }
        let mut ed = ProbeEmbedder;
        let mut rr = PathScorer;
        // top_files = 3: report/cv/xstats win content; identity_card reranks
        // last. With standalone filename chunks there is no post-hoc tier, so
        // identity_card stays out of the top 3 — ranking is honest.
        let (results, trace) = search_reranked_traced(
            "card",
            &db_path,
            &mut ed,
            &mut rr,
            K_CHUNKS,
            RERANK_CANDIDATES,
            3,
        )
        .expect("reranked traced");
        let paths: Vec<&str> = results.iter().map(|r| r.path.as_str()).collect();
        assert_eq!(
            paths,
            vec!["report.pdf", "cv_2023.pdf", "xstats.pdf"],
            "{paths:?}"
        );
        assert!(
            !paths.contains(&"identity_card.pdf"),
            "no tier injection: {paths:?}"
        );

        // The trace lists candidates in true rank order (descending score).
        let block = trace.fmt_block();
        assert!(block.contains("rerank order"), "{block}");
        assert!(!block.contains("filename match tier"), "{block}");
        let i0 = block.find("#0 report.pdf").expect("rank #0 line");
        let i1 = block.find("#1 cv_2023.pdf").expect("rank #1 line");
        let i2 = block.find("#2 xstats.pdf").expect("rank #2 line");
        let i3 = block.find("#3 identity_card.pdf").expect("rank #3 line");
        assert!(i0 < i1 && i1 < i2 && i2 < i3, "{block}");
    }

    #[test]
    fn greek_filename_chunk_surfaces_for_transliterated_query() {
        let (db_path, conn) = temp_db("greek_fname_rerank");
        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES \
             ('report.pdf', 0, 10, 'h1'), ('Ταυτότητα.pdf', 0, 10, 'h2')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES \
             ('report.pdf', 1, 0, 'Statistical survival analysis for clinical trials.'), \
             ('Ταυτότητα.pdf', 1, 0, 'The holder signature lines are scanned here.'), \
             ('Ταυτότητα.pdf', 1, 1000000000, '[filename match] Ταυτότητα 04-12-2025 15.16 ταυτοτητα taytoteta taftotita')",
            [],
        )
        .unwrap();
        let mut rep = vec![0.0f32; 1024];
        rep[0] = 1.0;
        let mut id = vec![0.0f32; 1024];
        id[0] = 0.9;
        conn.execute(
            "INSERT INTO chunk_embeddings(chunk_rowid, embedding) VALUES \
             (1, ?1), (2, ?2), (3, ?3)",
            rusqlite::params![
                serialize_float32(&rep),
                serialize_float32(&id),
                serialize_float32(&id)
            ],
        )
        .unwrap();
        assert!(ensure_chunks_fts_backfilled(&conn).expect("backfill"));
        drop(conn);

        // Scorer: rewards the transliterated filename alias strongly.
        struct TranslitScorer;
        impl crate::rerank::Scorer for TranslitScorer {
            fn score_pairs(&mut self, _q: &str, docs: &[String]) -> anyhow::Result<Vec<f32>> {
                Ok(docs
                    .iter()
                    .map(|d| {
                        if d.contains("taytoteta") {
                            0.95
                        } else if d.contains("Statistical") {
                            0.60
                        } else {
                            0.05
                        }
                    })
                    .collect())
            }
        }
        let mut ed = ProbeEmbedder;
        let mut rr = TranslitScorer;
        let (results, trace) = search_reranked_traced(
            "taytoteta",
            &db_path,
            &mut ed,
            &mut rr,
            K_CHUNKS,
            RERANK_CANDIDATES,
            2,
        )
        .expect("reranked traced");
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].path, "Ταυτότητα.pdf");
        assert_eq!(results[0].page, 1);
        assert!(results[0].snippet.starts_with("[filename match]"));
        assert!((results[0].distance - 0.95).abs() < 1e-6);
        assert_eq!(results[1].path, "report.pdf");

        let block = trace.fmt_block();
        assert!(block.contains("rerank order"), "{block}");
        let i0 = block.find("#0 Ταυτότητα.pdf").expect("rank #0 line");
        let i1 = block.find("#1 report.pdf").expect("rank #1 line");
        assert!(i0 < i1, "{block}");
    }

    #[test]
    fn identity_filename_chunk_surfaces_for_id_query() {
        // A scanned identity card has no content chunks; its standalone
        // filename chunk must surface for the short Latin query "ID" even
        // though the chunk text shares no token with the query. No alias
        // dictionary exists anymore — the bridge is the semantic query
        // expansion, which retrieves the token-space neighbors of the query
        // embedding (the transliteration variants) and feeds them to the
        // reranker input.
        use crate::names::expand_document_name;
        let (db_path, conn) = temp_db("fname_identity_semexp");
        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES \
             ('report.pdf', 0, 10, 'h1'), ('Ταυτότητα.pdf', 0, 10, 'h2')",
            [],
        )
        .unwrap();
        let fname_text = format!(
            "{} {}",
            crate::names::FILENAME_MATCH_SNIPPET_PREFIX,
            expand_document_name("Ταυτότητα 04-12-2025 15.16")
        );
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES \
             ('report.pdf', 1, 0, 'Statistical survival analysis for clinical trials.'), \
             ('Ταυτότητα.pdf', 1, 1000000000, ?1)",
            rusqlite::params![fname_text],
        )
        .unwrap();
        let mut rep = vec![0.0f32; 1024];
        rep[0] = 0.9;
        let mut id = vec![0.0f32; 1024];
        id[0] = 1.0;
        conn.execute(
            "INSERT INTO chunk_embeddings(chunk_rowid, embedding) VALUES \
             (1, ?1), (2, ?2)",
            rusqlite::params![serialize_float32(&rep), serialize_float32(&id)],
        )
        .unwrap();
        assert!(ensure_chunks_fts_backfilled(&conn).expect("backfill"));
        drop(conn);

        /// Token-overlap scorer approximating the cross-encoder behavior that
        /// failed the identity before expansion: high iff the (now enriched)
        /// query and the document share any token.
        struct TokenOverlapScorer;
        impl crate::rerank::Scorer for TokenOverlapScorer {
            fn score_pairs(&mut self, q: &str, docs: &[String]) -> anyhow::Result<Vec<f32>> {
                let qt: HashSet<String> = super::query_tokens(q).into_iter().collect();
                Ok(docs
                    .iter()
                    .map(|d| {
                        let dt: HashSet<String> = super::query_tokens(d).into_iter().collect();
                        if qt.intersection(&dt).next().is_some() {
                            0.95
                        } else if d.contains("Statistical") {
                            0.60
                        } else {
                            0.05
                        }
                    })
                    .collect())
            }
        }
        /// Deterministic embedder covering both spaces used by the pipeline:
        /// chunk embeddings (identity chunk near the "ID" query) and token
        /// embeddings (transliteration variants near the "ID" query), so the
        /// semantic expansion surfaces exactly the identity vocabulary.
        struct IdentityTokenEmbedder;
        impl Embedder for IdentityTokenEmbedder {
            fn embed(&mut self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
                Ok(texts
                    .iter()
                    .map(|t| {
                        let mut v = vec![0.0f32; 1024];
                        if t == "ID"
                            || t.contains("taytoteta")
                            || t.contains("ταυτοτητα")
                            || t.contains("taftotita")
                            || t.contains("Ταυτότητα")
                        {
                            v[0] = 1.0;
                        } else {
                            v[1] = 1.0;
                        }
                        v
                    })
                    .collect())
            }
        }
        let mut ed = IdentityTokenEmbedder;
        let mut rr = TokenOverlapScorer;
        let (results, trace) = search_reranked_traced(
            "ID",
            &db_path,
            &mut ed,
            &mut rr,
            K_CHUNKS,
            RERANK_CANDIDATES,
            2,
        )
        .expect("reranked traced");
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].path, "Ταυτότητα.pdf");
        assert_eq!(results[0].page, 1);
        assert!(results[0].snippet.starts_with("[filename match]"));
        assert!((results[0].distance - 0.95).abs() < 1e-6);
        let block = trace.fmt_block();
        assert!(
            block.contains("step semantic query expansion: hot=true"),
            "{block}"
        );
        let i0 = block.find("#0 Ταυτότητα.pdf").expect("rank #0 line");
        let i1 = block.find("#1 report.pdf").expect("rank #1 line");
        assert!(i0 < i1, "{block}");
    }

    use super::*;
    use crate::encoder::Embedder;

    fn temp_db(name: &str) -> (std::path::PathBuf, Connection) {
        let dir =
            std::env::temp_dir().join(format!("rspdf_search_test_{}_{}", std::process::id(), name));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("t.db");
        let conn = connect(&db_path).expect("connect");
        setup_schema(&conn).expect("setup_schema");
        (db_path, conn)
    }

    #[test]
    fn fts_query_tokenizes_quotes_and_or_joins() {
        assert_eq!(
            fts_query("Solar energy"),
            Some("\"solar\" OR \"energy\"".to_string())
        );
        assert_eq!(
            fts_query("net-metering 2025!"),
            Some("\"net\" OR \"metering\" OR \"2025\"".to_string())
        );
        assert_eq!(
            fts_query("C++ & Rust"),
            Some("\"c\" OR \"rust\"".to_string())
        );
    }

    #[test]
    fn fts_query_folds_greek_accents_and_lowercases() {
        // Stored FTS text is folded by normalize_for_fts, so query tokens must
        // be folded identically: ενέργεια -> ενεργεια, Ηλιακή -> ηλιακη.
        assert_eq!(
            fts_query("Η ηλιακή ενέργεια"),
            Some("\"η\" OR \"ηλιακη\" OR \"ενεργεια\"".to_string())
        );
    }

    #[test]
    fn fts_query_returns_none_without_tokens() {
        assert_eq!(fts_query(""), None);
        assert_eq!(fts_query("!!! ??? --- ..."), None);
        assert_eq!(fts_query("   "), None);
    }

    #[test]
    fn semantic_query_expansion_mines_token_neighbor_terms() {
        // Identity chunk text with NO aliases: it shares zero tokens with the
        // query "ID". The expansion must surface the token-space neighbors of
        // the query embedding — the transliteration variants — so the
        // reranker sees them.
        let (_db_path, conn) = temp_db("semexp_tokens");
        conn.execute(
            "INSERT INTO token_embeddings(token) VALUES \
             ('taytoteta'), ('ταυτοτητα'), ('taftotita'), ('rib'), \
             ('filename'), ('match'), ('04')",
            [],
        )
        .unwrap();
        let mut near = vec![0.0f32; 1024];
        near[0] = 1.0;
        let mut far = vec![0.0f32; 1024];
        far[1] = 1.0;
        conn.execute(
            "INSERT INTO token_embeddings_vec(token_rowid, embedding) VALUES \
             (1, ?1), (2, ?1), (3, ?1), (4, ?2), (5, ?2), (6, ?2), (7, ?2)",
            rusqlite::params![serialize_float32(&near), serialize_float32(&far)],
        )
        .unwrap();
        let q_blob = serialize_float32(&near);
        let (q, lines) = semantic_query_expansion(&conn, &q_blob, "ID").expect("expansion");
        assert!(q.starts_with("ID"), "{q}");
        assert!(q.contains("taytoteta"), "{q}");
        assert!(q.contains("ταυτοτητα"), "{q}");
        // Stopwords, date tokens, and query tokens must never be mined.
        for bad in ["04", "filename", "match", "id"] {
            assert!(
                !q.split_whitespace().any(|t| t == bad),
                "expansion {q} contains mined token {bad}"
            );
        }
        assert!(lines.iter().any(|l| l.contains("tokens:")), "{lines:?}");
        // Deterministic.
        let (q2, _) = semantic_query_expansion(&conn, &q_blob, "ID").expect("expansion again");
        assert_eq!(q, q2);
    }

    #[test]
    fn semantic_query_expansion_runs_even_for_lexical_queries() {
        // A query that already shares a token with the corpus must still be
        // expanded. The old token-overlap shortcut made the same query expand
        // or skip depending on which equal-score candidate led the fusion.
        let (_db_path, conn) = temp_db("semexp_always_on");
        conn.execute(
            "INSERT INTO token_embeddings(token) VALUES ('taytoteta'), ('ταυτοτητα'), ('rib')",
            [],
        )
        .unwrap();
        let mut near = vec![0.0f32; 1024];
        near[0] = 1.0;
        conn.execute(
            "INSERT INTO token_embeddings_vec(token_rowid, embedding) VALUES (1, ?1), (2, ?1), (3, ?1)",
            rusqlite::params![serialize_float32(&near)],
        )
        .unwrap();
        let q_blob = serialize_float32(&near);
        // "taytoteta" is a corpus token, so the old bridge check would skip.
        let (q, lines) = semantic_query_expansion(&conn, &q_blob, "taytoteta").expect("expansion");
        assert!(q.starts_with("taytoteta "), "{q}");
        for mined in ["ταυτοτητα", "rib"] {
            assert!(
                q.split_whitespace().any(|t| t == mined),
                "missing {mined} in {q}"
            );
        }
        assert!(lines.iter().any(|l| l.contains("tokens:")), "{lines:?}");
        assert!(
            !lines
                .iter()
                .any(|l| l.contains("skipped: candidates already share tokens")),
            "{lines:?}"
        );
    }

    #[test]
    fn semantic_query_expansion_noop_without_semantic_tokens() {
        let (_db_path, conn) = temp_db("semexp_no_tokens");
        let q_blob = serialize_float32(&vec![1.0f32; 1024]);
        let (q, lines) = semantic_query_expansion(&conn, &q_blob, "ID").expect("expansion empty");
        assert_eq!(q, "ID");
        assert!(
            lines.iter().any(|l| l.contains("no semantic tokens")),
            "{lines:?}"
        );
    }

    #[test]
    fn fts5_search_hits_english_and_greek() {
        let (_dir, conn) = temp_db("fts");
        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES ('a.pdf', 0, 10, 'h')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES ('a.pdf', 1, 0, 'Η ηλιακή ενέργεια παράγει ρεύμα.')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES ('a.pdf', 1, 1, 'Solar energy systems with photovoltaic panels.')",
            [],
        )
        .unwrap();
        assert!(ensure_chunks_fts_backfilled(&conn).expect("backfill"));

        let greek = fts5_search(&conn, "ενέργεια", 50).expect("greek search");
        assert_eq!(greek.len(), 1);
        assert_eq!(greek[0].0, 1, "Greek hit should be chunk rowid 1");

        let english = fts5_search(&conn, "photovoltaic panels", 50).expect("english search");
        assert_eq!(english.len(), 1);
        assert_eq!(english[0].0, 2, "English hit should be chunk rowid 2");

        // rank is BM25: finite; lower is better.
        assert!(greek[0].1.is_finite());
        assert!(english[0].1.is_finite());
    }

    #[test]
    fn fts5_search_empty_without_recognized_tokens() {
        let (_dir, conn) = temp_db("no_tokens");
        assert!(fts5_search(&conn, "!!!", 50).unwrap().is_empty());
        assert!(fts5_search(&conn, "", 50).unwrap().is_empty());
    }

    #[test]
    fn rrf_fuse_prefers_candidates_in_both_lists() {
        let dense = [(1, 0.0), (2, 0.5)];
        let lexical = [(1, 0.0)];
        let scores = rrf_fuse(&dense, &lexical, 60.0);
        assert_eq!(scores.len(), 2);
        assert!(
            scores[&1] > scores[&2],
            "dual-list candidate must score higher"
        );
        assert!((scores[&1] - 2.0 / 61.0).abs() < 1e-12);
        assert!((scores[&2] - 1.0 / 62.0).abs() < 1e-12);
    }

    #[test]
    fn rrf_fuse_earlier_rank_contributes_more() {
        let dense = [(1, 0.0), (2, 0.1), (3, 0.2)];
        let scores = rrf_fuse(&dense, &[], 60.0);
        assert!(scores[&1] > scores[&2]);
        assert!(scores[&2] > scores[&3]);
    }

    #[test]
    fn rrf_fuse_empty_inputs_yield_empty_map() {
        assert!(rrf_fuse(&[], &[], 60.0).is_empty());
    }

    /// Deterministic embedder: 1024-dim vector whose first element is chosen by
    /// keyword presence, so dense ranking is predictable in tests.
    struct ProbeEmbedder;
    impl Embedder for ProbeEmbedder {
        fn embed(&mut self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
            Ok(texts
                .iter()
                .map(|t| {
                    let mut v = vec![0.0f32; 1024];
                    v[0] = if t.contains("photovoltaic")
                        || t.contains("solar")
                        || t.contains("energy")
                    {
                        1.0
                    } else {
                        2.0
                    };
                    v
                })
                .collect())
        }
    }

    #[test]
    fn search_fuses_dense_and_lexical_rankings() {
        let (db_path, conn) = temp_db("hybrid");
        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES ('alpha.pdf', 0, 10, 'h1'), ('beta.pdf', 0, 10, 'h2')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES ('alpha.pdf', 1, 0, 'Solar energy systems with photovoltaic panels.'), ('beta.pdf', 1, 0, 'Statistical survival analysis for clinical trials.')",
            [],
        )
        .unwrap();

        // Dense embeddings match ProbeEmbedder's rule: alpha -> [1,0,...],
        // beta -> [2,0,...].
        let mut a = vec![0.0f32; 1024];
        a[0] = 1.0;
        let mut b = vec![0.0f32; 1024];
        b[0] = 2.0;
        conn.execute(
            "INSERT INTO chunk_embeddings(chunk_rowid, embedding) VALUES (1, ?), (2, ?)",
            rusqlite::params![serialize_float32(&a), serialize_float32(&b)],
        )
        .unwrap();
        assert!(ensure_chunks_fts_backfilled(&conn).expect("backfill"));
        drop(conn);

        // "photovoltaic" hits alpha in both dense (embedding [1,...]) and
        // lexical (token present). Alpha should outrank beta.
        let mut ed = ProbeEmbedder;
        let results = search(
            "photovoltaic panels",
            &db_path,
            &mut ed,
            K_CHUNKS,
            TOP_FILES,
        )
        .expect("search");
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].path, "alpha.pdf");
        assert_eq!(results[0].page, 1);
        // alpha is rank 0 in both lists -> 2/(60+1); beta rank 1 dense-only -> 1/62.
        assert!((results[0].distance - 2.0f32 / 61.0).abs() < 1e-6);
        assert_eq!(results[1].path, "beta.pdf");

        // "survival" hits beta in both lists -> beta comes first.
        let mut ed = ProbeEmbedder;
        let results = search("survival", &db_path, &mut ed, K_CHUNKS, TOP_FILES).expect("search");
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].path, "beta.pdf");
        assert!((results[0].distance - 2.0f32 / 61.0).abs() < 1e-6);
        assert_eq!(results[1].path, "alpha.pdf");

        let dir =
            std::env::temp_dir().join(format!("rspdf_search_test_hybrid_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn filename_fts_search_matches_basename_tokens() {
        let (_dir, conn) = temp_db("fname_fts");
        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES \
             ('work/cv_2023.pdf', 0, 10, 'h1'), ('work/report.pdf', 0, 10, 'h2')",
            [],
        )
        .unwrap();
        assert!(ensure_files_fts_backfilled(&conn).expect("backfill"));

        let hits = filename_fts_search(&conn, "cv").expect("search");
        assert_eq!(hits, vec!["work/cv_2023.pdf"]);

        // Case-insensitive and tokenized: underscore splits, so CV / 2023.
        let hits = filename_fts_search(&conn, "CV 2023").expect("search");
        assert_eq!(hits, vec!["work/cv_2023.pdf"]);

        let misses = filename_fts_search(&conn, "xyzzy").expect("search");
        assert!(misses.is_empty());
    }

    #[test]
    fn filename_token_match_is_whole_word_not_substring() {
        // "AristeIDis" contains "ID" as a substring but not as a token. FTS5
        // quoted-token matching must not surface it for the query "ID" — nor a
        // chunk whose only mention is "IDs" (different token).
        let (_dir, conn) = temp_db("fname_wholeword");
        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES \
             ('AristeIDis_notes.pdf', 0, 10, 'h1')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES \
             ('AristeIDis_notes.pdf', 1, 0, 'The project IDs are stored internally.')",
            [],
        )
        .unwrap();
        assert!(ensure_files_fts_backfilled(&conn).expect("backfill"));
        assert!(ensure_chunks_fts_backfilled(&conn).expect("backfill"));

        let names = filename_fts_search(&conn, "ID").expect("search");
        assert!(
            names.is_empty(),
            "substring 'ID' inside 'AristeIDis' must not match, got {names:?}"
        );

        let hits = fts5_search(&conn, "ID", 50).expect("search");
        assert!(
            hits.is_empty(),
            "token 'ids' must not match standalone 'id'"
        );
    }

    #[test]
    fn search_ranks_content_hits_above_filename_matches() {
        let (db_path, conn) = temp_db("fname_hybrid");
        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES \
             ('cv_2023.pdf', 0, 10, 'h1'), ('report.pdf', 0, 10, 'h2')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES \
             ('cv_2023.pdf', 1, 0, 'Soil chemistry and pH levels.'), \
             ('report.pdf', 1, 0, 'Statistical survival analysis for clinical trials.')",
            [],
        )
        .unwrap();

        // Dense distances: report (1.0) is closer to the query embedding
        // (2.0) than cv (4.0); lexical finds no content tokens. Only the
        // basename can surface cv — as a *fallback tier*, below report's
        // content evidence.
        let mut cv = vec![0.0f32; 1024];
        cv[0] = 4.0;
        let mut rep = vec![0.0f32; 1024];
        rep[0] = 1.0;
        conn.execute(
            "INSERT INTO chunk_embeddings(chunk_rowid, embedding) VALUES (1, ?), (2, ?)",
            rusqlite::params![serialize_float32(&cv), serialize_float32(&rep)],
        )
        .unwrap();
        assert!(ensure_chunks_fts_backfilled(&conn).expect("backfill"));
        drop(conn);

        let mut ed = ProbeEmbedder;
        let results = search("cv", &db_path, &mut ed, K_CHUNKS, TOP_FILES).expect("search");
        assert_eq!(results.len(), 2);
        // report = dense rank 0 -> 1/(60+0+1); cv = dense rank 1 -> 1/62.
        assert_eq!(results[0].path, "report.pdf");
        assert!((results[0].distance - 1.0f32 / 61.0).abs() < 1e-6);
        assert_eq!(results[1].path, "cv_2023.pdf");
        assert!(results[0].distance > results[1].distance);
    }

    #[test]
    fn search_surfaces_filename_matches_as_content_hits_when_injected() {
        // Mirrors the indexer's standalone filename chunk: a file's name text
        // lives in its own chunk (here crafted manually), so a name-matched
        // file becomes a genuine content hit: lexical rank 0 + dense rank 1
        // (cv distance 4.0) beats report's dense-only content hit (distance 1.0).
        let (db_path, conn) = temp_db("fname_injected");
        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES \
             ('cv_2023.pdf', 0, 10, 'h1'), ('report.pdf', 0, 10, 'h2')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES \
             ('cv_2023.pdf', 1, 0, 'cv_2023\nSoil chemistry and pH levels.'), \
             ('report.pdf', 1, 0, 'Statistical survival analysis for clinical trials.')",
            [],
        )
        .unwrap();

        let mut cv = vec![0.0f32; 1024];
        cv[0] = 4.0;
        let mut rep = vec![0.0f32; 1024];
        rep[0] = 1.0;
        conn.execute(
            "INSERT INTO chunk_embeddings(chunk_rowid, embedding) VALUES (1, ?), (2, ?)",
            rusqlite::params![serialize_float32(&cv), serialize_float32(&rep)],
        )
        .unwrap();
        assert!(ensure_chunks_fts_backfilled(&conn).expect("backfill"));
        drop(conn);

        let mut ed = ProbeEmbedder;
        let results = search("cv", &db_path, &mut ed, K_CHUNKS, TOP_FILES).expect("search");
        assert_eq!(results.len(), 2);
        // cv = lexical rank 0 (1/61) + dense rank 1 (1/62); report = dense rank 0.
        assert_eq!(results[0].path, "cv_2023.pdf");
        assert!((results[0].distance - (1.0f32 / 61.0 + 1.0f32 / 62.0)).abs() < 1e-6);
        assert_eq!(results[1].path, "report.pdf");
        assert!(results[0].distance > results[1].distance);
    }

    /// Deterministic reranker: rewards docs mentioning a keyword, mimicking the
    /// cross-encoder's ability to override the bi-encoder/RRF order.
    struct ProbeReranker;
    impl Scorer for ProbeReranker {
        fn score_pairs(&mut self, _query: &str, docs: &[String]) -> anyhow::Result<Vec<f32>> {
            Ok(docs
                .iter()
                .map(|d| {
                    if d.contains("recursion") {
                        0.95
                    } else if d.contains("survival") {
                        0.60
                    } else {
                        0.05
                    }
                })
                .collect())
        }
    }

    #[test]
    fn fused_candidates_returns_best_chunk_per_file_with_text() {
        let (db_path, conn) = temp_db("cands");
        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES ('alpha.pdf', 0, 10, 'h1'), ('beta.pdf', 0, 10, 'h2')",
            [],
        )
        .unwrap();
        // Two chunks of alpha; the second holds the closest vector.
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES ('alpha.pdf', 1, 0, 'Solar energy systems.'), ('alpha.pdf', 2, 1, 'Photovoltaic panels convert sunlight into electricity.'), ('beta.pdf', 1, 0, 'Statistical survival analysis for clinical trials.')",
            [],
        )
        .unwrap();
        let mut a = vec![0.0f32; 1024];
        a[0] = 1.0;
        let mut a2 = vec![0.0f32; 1024];
        a2[0] = 0.5;
        let mut b = vec![0.0f32; 1024];
        b[0] = 2.0;
        conn.execute(
            "INSERT INTO chunk_embeddings(chunk_rowid, embedding) VALUES (1, ?), (2, ?), (3, ?)",
            rusqlite::params![
                serialize_float32(&a),
                serialize_float32(&a2),
                serialize_float32(&b)
            ],
        )
        .unwrap();
        assert!(ensure_chunks_fts_backfilled(&conn).expect("backfill"));
        drop(conn);

        let mut ed = ProbeEmbedder;
        let cands =
            fused_candidates("photovoltaic", &db_path, &mut ed, K_CHUNKS, 25).expect("candidates");
        assert_eq!(cands.len(), 2);
        let alpha = cands.iter().find(|c| c.path == "alpha.pdf").expect("alpha");
        assert_eq!(alpha.page, 2, "best chunk per file is selected");
        assert!(alpha.text.contains("Photovoltaic"));
        let beta = cands.iter().find(|c| c.path == "beta.pdf").expect("beta");
        assert!(alpha.fused_score > beta.fused_score);

        let dir =
            std::env::temp_dir().join(format!("rspdf_search_test_cands_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn search_dense_only_orders_by_dense_distance_best_chunk_per_file() {
        let (db_path, conn) = temp_db("dense");
        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES ('alpha.pdf', 0, 10, 'h1'), ('beta.pdf', 0, 10, 'h2'), ('gamma.pdf', 0, 10, 'h3')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES ('alpha.pdf', 1, 0, 'Photovoltaic solar energy systems.'), ('alpha.pdf', 2, 1, 'Photovoltaic sizing for rooftops.'), ('beta.pdf', 1, 0, 'Statistical survival analysis.'), ('gamma.pdf', 1, 0, 'Recursion and call stacks.')",
            [],
        )
        .unwrap();
        // Dense distances: alpha chunk 1 -> 1.0, alpha chunk 2 -> 0.9,
        // beta -> 2.0, gamma -> 3.0.
        let mut a = vec![0.0f32; 1024];
        a[0] = 1.0;
        let mut a2 = vec![0.0f32; 1024];
        a2[0] = 0.9;
        let mut b = vec![0.0f32; 1024];
        b[0] = 2.0;
        let mut g = vec![0.0f32; 1024];
        g[0] = 3.0;
        conn.execute(
            "INSERT INTO chunk_embeddings(chunk_rowid, embedding) VALUES (1, ?), (2, ?), (3, ?), (4, ?)",
            rusqlite::params![
                serialize_float32(&a),
                serialize_float32(&a2),
                serialize_float32(&b),
                serialize_float32(&g)
            ],
        )
        .unwrap();
        assert!(ensure_chunks_fts_backfilled(&conn).expect("backfill"));
        drop(conn);

        let mut ed = ProbeEmbedder;
        let results = search_dense_only("photovoltaic", &db_path, &mut ed, K_CHUNKS, TOP_FILES)
            .expect("dense search");
        let paths: Vec<&str> = results.iter().map(|r| r.path.as_str()).collect();
        assert_eq!(paths, vec!["alpha.pdf", "beta.pdf", "gamma.pdf"]);
        // Best chunk per file: alpha has two dense hits (rowid 1 at distance
        // 0.0, rowid 2 at 0.1); either is a valid "best" representation, so
        // accept both pages and assert the chosen snippet is alpha's.
        assert!(
            (results[0].page == 1 && results[0].snippet.contains("Photovoltaic solar energy"))
                || (results[0].page == 2 && results[0].snippet.contains("Photovoltaic sizing")),
            "unexpected dense results: {results:?}"
        );
        assert!(results[0].distance > results[1].distance);
        assert!(results[1].distance > results[2].distance);

        let dir =
            std::env::temp_dir().join(format!("rspdf_search_test_dense_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn search_reranked_orders_by_reranker_score_only() {
        let (db_path, conn) = temp_db("rerank");
        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES ('alpha.pdf', 0, 10, 'h1'), ('beta.pdf', 0, 10, 'h2'), ('gamma.pdf', 0, 10, 'h3')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES ('alpha.pdf', 1, 0, 'Photovoltaic solar energy systems.'), ('beta.pdf', 1, 0, 'Statistical survival analysis for clinical trials.'), ('gamma.pdf', 1, 0, 'A deep dive into recursion and call stacks.')",
            [],
        )
        .unwrap();
        // Dense order: alpha (1.0) < beta (2.0) < gamma (3.0). The reranker
        // probe deliberately reverses it: gamma > beta > alpha.
        let mut a = vec![0.0f32; 1024];
        a[0] = 1.0;
        let mut b = vec![0.0f32; 1024];
        b[0] = 2.0;
        let mut g = vec![0.0f32; 1024];
        g[0] = 3.0;
        conn.execute(
            "INSERT INTO chunk_embeddings(chunk_rowid, embedding) VALUES (1, ?), (2, ?), (3, ?)",
            rusqlite::params![
                serialize_float32(&a),
                serialize_float32(&b),
                serialize_float32(&g)
            ],
        )
        .unwrap();
        assert!(ensure_chunks_fts_backfilled(&conn).expect("backfill"));
        drop(conn);

        let mut ed = ProbeEmbedder;
        let mut rr = ProbeReranker;
        let results = search_reranked(
            "photovoltaic panels",
            &db_path,
            &mut ed,
            &mut rr,
            K_CHUNKS,
            25,
            TOP_FILES,
        )
        .expect("reranked search");
        assert_eq!(results.len(), 3);
        let paths: Vec<&str> = results.iter().map(|r| r.path.as_str()).collect();
        assert_eq!(paths, vec!["gamma.pdf", "beta.pdf", "alpha.pdf"]);
        assert!((results[0].distance - 0.95).abs() < 1e-6);
        assert!((results[1].distance - 0.60).abs() < 1e-6);
        assert!((results[2].distance - 0.05).abs() < 1e-6);

        let dir =
            std::env::temp_dir().join(format!("rspdf_search_test_rerank_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn search_surfaces_chunkless_filename_match() {
        // A scanned/short CV has a files row + files_fts row but ZERO chunks.
        // It cannot be ranked by content, so the filename fallback appends it
        // as a synthetic candidate — strictly below every chunk-backed hit.
        let (db_path, conn) = temp_db("fname_nochunks");
        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES \
             ('cv_2023.pdf', 0, 10, 'h1'), ('report.pdf', 0, 10, 'h2')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES \
             ('report.pdf', 1, 0, 'Statistical survival analysis for clinical trials.')",
            [],
        )
        .unwrap();

        // Only report has an embedding; cv contributes no chunks at all.
        let mut rep = vec![0.0f32; 1024];
        rep[0] = 1.0;
        conn.execute(
            "INSERT INTO chunk_embeddings(chunk_rowid, embedding) VALUES (1, ?)",
            rusqlite::params![serialize_float32(&rep)],
        )
        .unwrap();
        assert!(ensure_chunks_fts_backfilled(&conn).expect("backfill"));
        drop(conn);

        let mut ed = ProbeEmbedder;
        let results = search("cv", &db_path, &mut ed, K_CHUNKS, TOP_FILES).expect("search");
        let paths: Vec<&str> = results.iter().map(|r| r.path.as_str()).collect();
        assert_eq!(paths, vec!["report.pdf", "cv_2023.pdf"]);
        let cv = &results[1];
        assert_eq!(cv.page, 1);
        assert!(
            cv.snippet.starts_with("[filename match]"),
            "snippet: {}",
            cv.snippet
        );
        assert!((cv.distance - NAME_MATCH_BONUS as f32).abs() < 1e-6);
    }

    #[test]
    fn search_reranked_surfaces_chunkless_filename_match() {
        let (db_path, conn) = temp_db("fname_nochunks_rerank");
        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES \
             ('cv_2023.pdf', 0, 10, 'h1'), ('report.pdf', 0, 10, 'h2')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES \
             ('report.pdf', 1, 0, 'Statistical survival analysis for clinical trials.')",
            [],
        )
        .unwrap();
        let mut rep = vec![0.0f32; 1024];
        rep[0] = 1.0;
        conn.execute(
            "INSERT INTO chunk_embeddings(chunk_rowid, embedding) VALUES (1, ?)",
            rusqlite::params![serialize_float32(&rep)],
        )
        .unwrap();
        assert!(ensure_chunks_fts_backfilled(&conn).expect("backfill"));
        drop(conn);

        let mut ed = ProbeEmbedder;
        let mut rr = ProbeReranker;
        let results = search_reranked(
            "cv",
            &db_path,
            &mut ed,
            &mut rr,
            K_CHUNKS,
            RERANK_CANDIDATES,
            TOP_FILES,
        )
        .expect("reranked search");
        // Report's content scores 0.60 (survival); the filename-only cv scores
        // 0.05 (default), so report ranks first but cv must still surface.
        let paths: Vec<&str> = results.iter().map(|r| r.path.as_str()).collect();
        assert_eq!(paths, vec!["report.pdf", "cv_2023.pdf"]);
        let cv = &results[1];
        assert_eq!(cv.page, 1);
        assert!(
            cv.snippet.starts_with("[filename match]"),
            "snippet: {}",
            cv.snippet
        );
    }

    #[test]
    fn filename_fallback_does_not_duplicate_chunk_backed_match() {
        // A name-matched file that already has a boosted chunk must not appear
        // twice (it is skipped by the `present` set).
        let (db_path, conn) = temp_db("fname_dedup");
        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES \
             ('cv_2023.pdf', 0, 10, 'h1')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES \
             ('cv_2023.pdf', 2, 0, 'Soil chemistry and pH levels.')",
            [],
        )
        .unwrap();
        let mut cv = vec![0.0f32; 1024];
        cv[0] = 1.0;
        conn.execute(
            "INSERT INTO chunk_embeddings(chunk_rowid, embedding) VALUES (1, ?)",
            rusqlite::params![serialize_float32(&cv)],
        )
        .unwrap();
        assert!(ensure_chunks_fts_backfilled(&conn).expect("backfill"));
        drop(conn);

        let mut ed = ProbeEmbedder;
        let results = search("cv", &db_path, &mut ed, K_CHUNKS, TOP_FILES).expect("search");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].path, "cv_2023.pdf");
        // Real chunk snippet, not the synthetic fallback.
        assert!(
            results[0].snippet.contains("Soil chemistry"),
            "snippet: {}",
            results[0].snippet
        );
        assert_eq!(results[0].page, 2);
    }
}
