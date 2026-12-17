# Roadmap

## Tools

All tools are in the `tools/` folder. Each tool resolves its paths from its own location. Run each tool from any working directory.

Run a PowerShell tool with this command:

```text
powershell -ExecutionPolicy Bypass -File tools\<file name>.ps1
```

Run the Python tool with Python 3.

### `e2e_hotkey.ps1`

- **Purpose:** Verify the single-process watcher, session load, unload, and reload flow end to end.
- **When to run:** Run this tool after a change to the watcher, the popup, or the session lifecycle.
- **Expected output:** The tool prints check lines such as `SESSION_STARTED`, `SESSION_ENDED`, `SESSION_RELOADED`, and `QUIT_PROCESS_GONE`. It also prints the remaining processes.
- **Prerequisites:** Build `dist/` with `refresh_dist.ps1` first. The file `dist/pdfsearch.exe` must exist.
- **NOTE:** The tool reads the watcher thread id from `pdfsearch.log` and posts the same messages the keyboard hook posts.
- **WARNING:** This tool force-stops running `pdfsearch` processes before it starts.

### `e2e_rerank.ps1`

- **Purpose:** Run the Phase 5 acceptance harness with stages A through F.
- **When to run:** Run this tool before a release, or after a change to search, fusion, or reranking.
- **Expected output:** The tool prints `[PASS]` and `[FAIL]` lines for each stage, then a summary line. It deletes its temporary workspace when it ends.
- **Prerequisites:** Install WinLibs and Cargo on `PATH`. Keep `models/bge-m3-int8`, `models/jina-reranker-v2-int8`, and `testdata/rerank_corpus` in the repository root.
- **NOTE:** The tool exits with code 1 when at least one stage fails.

### `hover_drive.ps1`

- **Purpose:** Send mouse-hover messages to the visible popup window and report whether the process survives.
- **When to run:** Run this tool while `pdfsearch` is visible, to reproduce a hover crash.
- **Expected output:** The tool prints `HWND` and `TITLE`, then prints `ALIVE`. It prints `NO_WINDOW` when no window is found.
- **Prerequisites:** Start the app first with `hover_repro.cmd`. The window title must be `PDF Search`.
- **NOTE:** Exit code 3 means the process stopped. Exit code 0 means the process is alive.

### `make_testdata.py`

- **Purpose:** Generate smoke-test PDFs and the labeled rerank corpus under `testdata/`.
- **When to run:** Run this tool when test data is missing, or after a change to the corpus.
- **Expected output:** The tool writes PDF files in `testdata/` and `testdata/rerank_corpus/`. It also writes `queries.json` in `testdata/rerank_corpus/`.
- **Prerequisites:** Use Python 3 with PyMuPDF (`fitz`). A Greek-capable font is optional.
- **NOTE:** The tool prints a warning when it finds no Greek-capable font.

### `refresh_dist.ps1`

- **Purpose:** Build the release binaries and publish a self-contained `dist/` bundle.
- **When to run:** Run this tool after a code or model change, and before a portability check.
- **Expected output:** The tool copies one executable, the runtime DLLs, and both model folders into `dist/`. It prints the final bundle size.
- **Prerequisites:** Install Cargo and WinLibs on `PATH`. Keep both model folders in the repository root.
- **WARNING:** This tool deletes the current content of `dist/` before it copies new files.

### `run_e2e.ps1`

- **Purpose:** Run `e2e_rerank.ps1` and filter its output into a timestamped log.
- **When to run:** Run this tool for a short rerank acceptance pass with concise console output.
- **Expected output:** The tool writes `e2e_rerank_run_YYYYMMDD_HHMMSS.log` in `tools/`. It then prints the last 25 lines of that log.
- **Prerequisites:** Meet the prerequisites of `e2e_rerank.ps1` before you run this tool.

### `sign_dist.ps1`

- **Purpose:** Sign each PE file in `dist/` and report its Authenticode status.
- **When to run:** Run this tool before you ship a signed build. Run it without arguments to verify signatures only.
- **Expected output:** The tool prints one status line for every `.exe` and `.dll` file. It prints a warning when a signature is not valid.
- **Prerequisites:** Install the Windows SDK with `signtool.exe`. For signing, supply a PFX file or a certificate subject.
- **NOTE:** Without a certificate, the tool runs in verify-only mode.

### `target_diag.ps1`

- **Purpose:** Collect Defender, SmartScreen, driver, and crash evidence from the target PC.
- **When to run:** Run this tool on the target Windows 11 PC during triage.
- **Expected output:** The tool writes `tools/target_diag_output.txt` and then prints that file. The text file is a generated log. Do not edit it by hand.
- **Prerequisites:** Use an account that can read Windows event logs and Defender status.
- **NOTE:** The tool creates `target_diag_output.txt` on each run. Git ignores this file. Delete it after you review it.

### `verify_portable.ps1`

- **Purpose:** Prove that the `dist/` bundle runs when it is moved outside the repository tree.
- **When to run:** Run this tool after `refresh_dist.ps1`, and before you ship the bundle.
- **Expected output:** The tool prints `INDEX_OK`, `DB_NEXT_TO_EXE`, `SEARCH_OK`, `WATCHER_RESIDENT`, and `PORTABLE VERIFICATION PASSED`.
- **Prerequisites:** Create a complete `dist/` bundle with `refresh_dist.ps1` first.
- **WARNING:** This tool force-stops the watcher that it starts.

### Companion files

- `hover_repro.cmd` starts the app visibly for `hover_drive.ps1`. It is a batch file, not a PowerShell tool.
- `target_diag_output.txt` is generated by `target_diag.ps1`. Git ignores it.
