# build_index.py
import os, sys, time, argparse
from pathlib import Path
from tqdm import tqdm

from db import setup_db, connect
from indexer import index_pdf

EXCLUDE_DIRS = {
    "appdata", "$recycle.bin", "node_modules", ".git", ".hg", ".svn",
    "__pycache__", ".venv", "venv", "env", ".env",
    ".cache", ".conda", "anaconda3", "miniconda3", "site-packages",
    ".vscode", ".idea", ".gradle", ".nuget", ".cargo", ".rustup",
    "onedrive", "dropbox", "google drive",
    ".ollama", "models",
    "tmp", "temp", "windows",
}
MAX_SIZE_MB = 200
MAX_PATH_LEN = 240

def iter_pdfs(root: Path):
    root = root.resolve()
    def _onerror(err):                       # ignore PermissionError etc.
        pass
    for dirpath, dirnames, filenames in os.walk(
            root, followlinks=False, onerror=_onerror):
        dirnames[:] = [d for d in dirnames if d.lower() not in EXCLUDE_DIRS]
        for fn in filenames:
            if not fn.lower().endswith(".pdf"):
                continue
            p = Path(dirpath) / fn
            if len(str(p)) > MAX_PATH_LEN:
                continue
            try:
                if p.stat().st_size > MAX_SIZE_MB * 1024 * 1024:
                    continue
            except OSError:
                continue
            yield p

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=r"C:\Users\Aris_")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    setup_db()
    conn = connect()

    print(f"Scanning {args.root} ...", flush=True)
    pdfs = list(iter_pdfs(Path(args.root)))
    if args.limit:
        pdfs = pdfs[:args.limit]
    print(f"Found {len(pdfs)} PDFs", flush=True)

    ok = skip = fail = 0
    t0 = time.time()
    pbar = tqdm(pdfs, unit="file", desc="Indexing",
                dynamic_ncols=True, smoothing=0.05)
    for pdf in pbar:
        pbar.set_description(f"Indexing {pdf.name[:38]}")
        try:
            if index_pdf(pdf, conn):
                ok += 1
            else:
                skip += 1
        except Exception as e:
            fail += 1
            tqdm.write(f"FAIL {pdf}: {type(e).__name__}: {e}")
        pbar.set_postfix(ok=ok, skip=skip, fail=fail, refresh=False)
    pbar.close()

    el = time.time() - t0
    print(f"\nDone in {el:.0f}s ({len(pdfs)/max(el,1e-9):.1f} files/s) — "
          f"indexed={ok} unchanged={skip} failed={fail}")
    conn.close()

if __name__ == "__main__":
    main()