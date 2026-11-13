//! Temporary diagnostic: dump chunk rows from a PDFSEARCH_DB sqlite file.
//! Usage: `cargo run --example ocr_dump_probe <db_file>`

use rusqlite::Connection;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let db = args.first().map(|s| s.as_str()).unwrap_or("search.db");
    let conn = Connection::open(db).expect("open db");
    let mut schema = conn
        .prepare("SELECT name, sql FROM sqlite_master WHERE type='table' AND name='chunks'")
        .expect("prepare schema");
    for row in schema
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
        .unwrap()
    {
        let (n, s) = row.unwrap();
        println!("TABLE {n}:\n{s}");
    }
    let mut stmt = conn
        .prepare("SELECT * FROM chunks ORDER BY rowid LIMIT 5")
        .expect("prepare");
    let rows = stmt
        .query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Option<i64>>(2)?,
                r.get::<_, Option<i64>>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, i64>(5)?,
            ))
        })
        .expect("query");
    for row in rows {
        let (id, f, p, idx, text, ocr) = row.unwrap();
        println!(
            "id={id} file={f} page={p:?} idx={idx:?} ocr={ocr} len={} head={:?}",
            text.len(),
            &text[..text.len().min(160)]
        );
    }
}
