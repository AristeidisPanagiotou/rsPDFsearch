//! Search popup for the single-process PDF Search app.
//!
//! The process stays resident as a tiny hotkey watcher. `Ctrl+Alt+P` starts a
//! monolith *session*: the engine (BGE-M3 + reranker + corpus) is spawned, the
//! popup opens, and the session is dropped again when the popup closes —
//! including after a result is opened. The watcher and cpui event loop remain
//! alive between sessions. Rendering is CPU-only via cpui: no GPU, driver,
//! WARP or GL backend is involved.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;
use std::time::Duration;

use cpui::{App, AppControl, FileDialog, Key, Options, Ui, Window};

use crate::engine::{Cmd, EngineSession, Msg};
use crate::search::SearchResult;
use crate::{config, warn};

/// Window content size in logical pixels (the original compact popup).
const POPUP_WIDTH: f32 = 460.0;
const POPUP_HEIGHT: f32 = 300.0;
/// Fixed width for the four action buttons; the input beside each pair takes
/// the remaining row width.
const BUTTON_WIDTH: f32 = 80.0;
/// Two-line result rows: a name with native ellipsis and a muted detail line.
/// The extra height gives the list calm vertical rhythm without a taller window.
const RESULT_ROW_HEIGHT: f32 = 38.0;
/// Gap between the popup and the work-area edge when anchored bottom-right.
const SCREEN_MARGIN: f32 = 12.0;
/// How often to re-check engine progress while an operation is in flight.
const BUSY_POLL: Duration = Duration::from_millis(80);

enum UiCmd {
    /// Hotkey pressed: start a session when idle, end it when active.
    Toggle,
    /// Quit chord pressed: end the session and leave the process.
    Quit,
    /// Esc or a file open: close the popup and unload the monolith.
    EndSession,
}

struct PopupApp {
    cmd_tx: Sender<UiCmd>,
    cmd_rx: Receiver<UiCmd>,
    watching: bool,
    /// `Some` only while the popup is in use. Dropping it unloads the models.
    session: Option<EngineSession>,
    initial_session: bool,
    positioned: bool,
    query: String,
    root: String,
    results: Vec<SearchResult>,
    selected: Option<usize>,
    status: String,
    status_error: bool,
    error_dialog_shown: bool,
    busy_index: bool,
    busy_search: bool,
    model_ready: Option<bool>,
    reranker_ready: Option<bool>,
    db_ready: Option<bool>,
}

impl PopupApp {
    fn new(initial_session: bool) -> Self {
        let (cmd_tx, cmd_rx) = channel::<UiCmd>();
        Self {
            cmd_tx,
            cmd_rx,
            watching: false,
            session: None,
            initial_session,
            positioned: false,
            query: String::new(),
            root: String::new(),
            results: Vec::new(),
            selected: None,
            status: String::new(),
            status_error: false,
            error_dialog_shown: false,
            busy_index: false,
            busy_search: false,
            model_ready: None,
            reranker_ready: None,
            db_ready: None,
        }
    }

    fn window_options() -> Options {
        Options::new("PDF Search")
            .size(POPUP_WIDTH, POPUP_HEIGHT)
            .always_on_top(true)
            .visible(true)
    }

    /// Install the global hotkey hook once cpui gives us a waker.
    fn start_watcher(&mut self, waker: cpui::Waker) {
        if self.watching {
            return;
        }
        self.watching = true;
        let (watch_tx, watch_rx) = channel::<crate::watcher::WatchEvent>();
        if let Err(e) = crate::watcher::start(watch_tx, waker.clone()) {
            warn::append_error_log(&format!("watcher: {e}"));
            return;
        }
        // Forward the watcher's events onto the app's command channel.
        let cmd_tx = self.cmd_tx.clone();
        thread::spawn(move || {
            for event in watch_rx {
                let cmd = match event {
                    crate::watcher::WatchEvent::Toggle => UiCmd::Toggle,
                    crate::watcher::WatchEvent::Quit => UiCmd::Quit,
                };
                if cmd_tx.send(cmd).is_err() {
                    break;
                }
                waker.wake();
            }
        });
    }

    /// Start an in-process monolith session and open the popup. No model is
    /// loaded while the process is idling as a watcher.
    fn start_session(&mut self, app: &mut AppControl<'_>) {
        if self.session.is_some() {
            return;
        }
        warn::append_error_log("session started: monolith loaded");
        self.session = Some(EngineSession::spawn());
        self.query.clear();
        self.results.clear();
        self.selected = None;
        self.status.clear();
        self.status_error = false;
        self.error_dialog_shown = false;
        self.busy_index = false;
        self.busy_search = false;
        self.model_ready = None;
        self.reranker_ready = None;
        self.db_ready = None;
        self.positioned = false;
        if app.windows().contains(&Window::MAIN) {
            app.show_window(Window::MAIN);
        } else {
            app.open_window(Window::MAIN, Self::window_options());
        }
        app.focus_window(Window::MAIN);
    }

    /// End the monolith session. Dropping `EngineSession` sends the worker a
    /// shutdown command and joins it, releasing the model and reranker. The
    /// window is hidden (not the process), so the watcher stays alert.
    ///
    /// Defined in the second `impl PopupApp` block together with `root_options`.
    fn drain_engine_msgs(&mut self) {
        let msgs: Vec<Msg> = match self.session.as_ref() {
            Some(session) => session.msgs.try_iter().collect(),
            None => Vec::new(),
        };
        for m in msgs {
            match m {
                Msg::Progress(line) => {
                    self.status = line;
                    self.status_error = false;
                }
                Msg::DbReady(result) => self.db_ready = Some(result.is_ok()),
                Msg::ModelReady(result) => self.model_ready = Some(result.is_ok()),
                Msg::RerankerReady(result) => self.reranker_ready = Some(result.is_ok()),
                Msg::IndexDone(outcome) => {
                    self.busy_index = false;
                    match outcome {
                        Ok(stats) => {
                            self.db_ready = Some(true);
                            self.status = format!(
                                "indexed {} · unchanged {} · failed {} · scanned {}",
                                stats.indexed, stats.unchanged, stats.failed, stats.scanned
                            );
                            self.status_error = false;
                            warn::append_error_log(&format!(
                                "index finished: {} new, {} unchanged, {} failed, {} scanned",
                                stats.indexed, stats.unchanged, stats.failed, stats.scanned
                            ));
                        }
                        Err(e) => self.fail_op(format!("index failed: {e}")),
                    }
                }
                Msg::SearchDone(outcome) => {
                    self.busy_search = false;
                    match outcome {
                        Ok((results, reranked)) => {
                            self.results = results;
                            self.selected = None;
                            self.status = if self.results.is_empty() {
                                "no matches".to_string()
                            } else if reranked {
                                format!("{} result(s)", self.results.len())
                            } else {
                                format!(
                                    "{} result(s) (fused-only — reranker unavailable)",
                                    self.results.len()
                                )
                            };
                            self.status_error = false;
                        }
                        Err(e) => self.fail_op(format!("search failed: {e}")),
                    }
                }
            }
        }
    }

    fn is_model_unavailable(msg: &str) -> bool {
        msg.contains("model") || msg.contains("onnx") || msg.contains("ONNX")
    }

    fn fail_op(&mut self, msg: String) {
        self.status = msg.clone();
        self.status_error = true;
        warn::append_error_log(&msg);
        if Self::is_model_unavailable(&msg) && !self.error_dialog_shown {
            self.error_dialog_shown = true;
            if !self.watching {
                return;
            }
            warn::warn_dialog(
                "PDF Search",
                &format!(
                    "This operation could not run.\n\n{msg}\n\nTry again on the next session."
                ),
            );
        }
    }

    fn pipeline_hot(&self) -> bool {
        self.model_ready == Some(true)
            && self.reranker_ready == Some(true)
            && self.db_ready == Some(true)
    }

    fn pipeline_status_hint(&self) -> String {
        let mut missing: Vec<&str> = Vec::new();
        if self.model_ready != Some(true) {
            missing.push("model");
        }
        if self.reranker_ready != Some(true) {
            missing.push("reranker");
        }
        if self.db_ready != Some(true) {
            missing.push("index");
        }
        if missing.is_empty() {
            "idle".to_string()
        } else {
            format!("preparing ({})…", missing.join(", "))
        }
    }

    fn run_search(&mut self) {
        let query = self.query.trim().to_string();
        if !self.pipeline_hot() || query.is_empty() || self.busy_search || self.busy_index {
            return;
        }
        self.results.clear();
        self.selected = None;
        self.status = "searching…".to_string();
        self.status_error = false;
        self.busy_search = true;
        let Some(session) = self.session.as_ref() else {
            self.busy_search = false;
            return;
        };
        if session.engine.send(Cmd::Search { query }).is_err() {
            self.busy_search = false;
            self.fail_op("engine stopped unexpectedly".to_string());
        }
    }

    fn run_index(&mut self) {
        let root = self.root.trim().to_string();
        if root.is_empty() {
            self.status = "choose a folder to index".to_string();
            self.status_error = true;
            return;
        }
        if self.busy_index || self.busy_search {
            return;
        }
        self.busy_index = true;
        self.status = "indexing…".to_string();
        self.status_error = false;
        let Some(session) = self.session.as_ref() else {
            self.busy_index = false;
            return;
        };
        if session
            .engine
            .send(Cmd::Index {
                root: PathBuf::from(root),
                limit: None,
                ocr: crate::ocr::OcrConfig::default(),
            })
            .is_err()
        {
            self.busy_index = false;
            self.fail_op("engine stopped unexpectedly".to_string());
        }
    }

    /// Open a result with the chosen handler. The caller ends the session
    /// afterwards so the monolith is unloaded while the PDF is being read.
    fn open_selected(&mut self, index: usize, default: bool) {
        let Some(path) = self.results.get(index).map(|r| r.path.clone()) else {
            return;
        };
        self.selected = Some(index);
        if default {
            open_with_default_handler(&path);
        } else {
            reveal_in_explorer(&path);
        }
    }

    fn place_bottom_right(&mut self, ui: &mut Ui<'_>) {
        if self.positioned {
            return;
        }
        self.positioned = true;
        let Some(monitor) = ui.window_monitor() else {
            return;
        };
        let area = monitor.work_area;
        let (width, height) = ui.window_size();
        ui.set_window_position(
            area.right() - width - SCREEN_MARGIN,
            area.bottom() - height - SCREEN_MARGIN,
        );
    }

    fn wants_periodic_repaint(&self) -> bool {
        self.busy_search || self.busy_index
    }
}

impl App for PopupApp {
    fn ui(&mut self, ui: &mut Ui<'_>) {
        static FIRST_FRAME_LOGGED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let _ = FIRST_FRAME_LOGGED.get_or_init(|| {
            warn::append_error_log("ui: first frame rendered (cpui, CPU rasterizer)");
            true
        });

        self.place_bottom_right(ui);
        self.drain_engine_msgs();
        if self.wants_periodic_repaint() {
            ui.request_repaint_after(BUSY_POLL);
        }
        if ui.key_pressed(Key::Escape) {
            let _ = self.cmd_tx.send(UiCmd::EndSession);
            ui.waker().wake();
        }

        let mut open_requested: Option<(usize, bool)> = None;
        ui.column().w_fill().fill().p(10).gap(6).children(|ui| {
            // Two aligned rows: a wide field, then two equal-width actions.
            // Matching button widths keep both rows visually parallel.
            ui.row().w_fill().gap(8).children(|ui| {
                ui.text_input(&mut self.root)
                    .placeholder("PDF folder to index…")
                    .w_fill();
                if ui.button("Browse...").w(BUTTON_WIDTH).clicked() {
                    ui.show_file_dialog("browse", FileDialog::open_folder());
                }
                if ui
                    .button("Index")
                    .w(BUTTON_WIDTH)
                    .disabled(self.busy_index || self.busy_search)
                    .clicked()
                {
                    self.run_index();
                }
            });
            if let Some(paths) = ui.file_dialog_result("browse")
                && let Some(path) = paths.first()
            {
                self.root = path.to_string_lossy().into_owned();
            }

            ui.row().w_fill().gap(8).children(|ui| {
                let submitted = ui
                    .text_input(&mut self.query)
                    .placeholder("Search your PDFs…")
                    .w_fill()
                    .submitted();
                let can_search = self.pipeline_hot()
                    && !self.query.trim().is_empty()
                    && !self.busy_search
                    && !self.busy_index;
                if (ui
                    .button("Search")
                    .primary()
                    .w(BUTTON_WIDTH)
                    .disabled(!can_search)
                    .clicked()
                    || submitted)
                    && can_search
                {
                    self.run_search();
                }
                if ui.button("Logs...").w(BUTTON_WIDTH).clicked() {
                    open_session_log();
                }
            });

            ui.separator();

            let status = if self.status.is_empty() {
                self.pipeline_status_hint()
            } else {
                self.status.clone()
            };
            if self.status.is_empty() || !self.status_error {
                ui.text(status).w_fill().truncate().muted();
            } else {
                ui.text(status).w_fill().truncate();
            }

            // The hint is a caption above the list, never a sibling after it.
            // A fill-height list owns every remaining pixel, so a trailing
            // caption would sit on top of the last row instead of below it.
            ui.text("Double-click/Open to open · Esc: hide · Ctrl+Alt+P: toggle")
                .text_sm()
                .muted();

            if self.results.is_empty() {
                ui.text("no results yet").muted();
            }
            // Results share the exact row geometry of the two action rows
            // above: a fill-width text column, then two BUTTON_WIDTH actions
            // with the same gap. That puts Open directly under Browse/Search
            // and Explorer under Index/Logs, with an invisible column boundary.
            ui.list(self.results.len())
                .row_height(RESULT_ROW_HEIGHT)
                .fill()
                .show(|ui, row| {
                    ui.row().w_fill().gap(8).items_center().children(|ui| {
                        let result = &self.results[row];
                        let name = Path::new(&result.path)
                            .file_name()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or_else(|| result.path.clone());

                        // The name owns the fill column: left-aligned text with
                        // a pixel-accurate ellipsis from cpui. Only this column
                        // receives row clicks, so the action columns keep a
                        // strict, non-visible boundary of their own.
                        let (_, name_response) =
                            ui.column().w_fill().gap(2).children_with_response(|ui| {
                                {
                                    let line = ui.text(&name).w_fill().truncate();
                                    if self.selected == Some(row) {
                                        line.font_medium();
                                    }
                                }
                                ui.text(format!("p.{}  ·  {:.3}", result.page, result.distance))
                                    .text_sm()
                                    .muted();
                            });
                        if name_response.double_clicked() {
                            open_requested = Some((row, false));
                        } else if name_response.clicked() {
                            self.selected = Some(row);
                        }

                        // Same size and font as the top action buttons.
                        if ui.button("Open").w(BUTTON_WIDTH).clicked() {
                            open_requested = Some((row, true));
                        }
                        if ui.button("Explorer").w(BUTTON_WIDTH).clicked() {
                            open_requested = Some((row, false));
                        }
                    });
                });
        });

        if let Some((index, default)) = open_requested {
            self.open_selected(index, default);
            let _ = self.cmd_tx.send(UiCmd::EndSession);
            ui.waker().wake();
        }
    }

    fn update(&mut self, app: &mut AppControl<'_>) {
        if !self.watching {
            self.start_watcher(app.waker());
            if self.initial_session {
                self.start_session(app);
            }
        }
        // The user may have closed the window with its X button. cpui closes
        // it before this update, so treat a missing window plus a live session
        // as a session end and unload the monolith.
        let closed_by_user = self.session.is_some() && !app.windows().contains(&Window::MAIN);
        let cmds: Vec<UiCmd> = self.cmd_rx.try_iter().collect();
        for cmd in cmds {
            match cmd {
                UiCmd::Toggle => {
                    if self.session.is_some() {
                        self.end_session(app);
                    } else {
                        self.start_session(app);
                    }
                }
                UiCmd::Quit => {
                    self.end_session(app);
                    app.quit();
                }
                UiCmd::EndSession => self.end_session(app),
            }
        }
        if closed_by_user {
            self.end_session(app);
        }
        // Intentionally do NOT quit when no window is open. The watcher must
        // stay resident for the next hotkey press.
    }
}

impl PopupApp {
    fn end_session(&mut self, app: &mut AppControl<'_>) {
        if self.session.take().is_some() {
            warn::append_error_log("session ended: monolith unloaded (watcher resident)");
        }
        self.query.clear();
        self.results.clear();
        self.selected = None;
        self.status.clear();
        self.status_error = false;
        self.error_dialog_shown = false;
        self.busy_index = false;
        self.busy_search = false;
        self.model_ready = None;
        self.reranker_ready = None;
        self.db_ready = None;
        if app.windows().contains(&Window::MAIN) {
            app.hide_window(Window::MAIN);
        }
    }

    /// Shared options for the background runner. Window options are applied
    /// when `start_session` opens `Window::MAIN`.
    fn root_options() -> Options {
        Options::new("PDF Search")
    }
}

/// Open a path with its default Windows handler (via `cmd start`, no console).
fn open_with_default_handler(path: &str) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = std::process::Command::new("cmd")
            .arg("/C")
            .arg("start")
            .arg("")
            .arg(path)
            .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
            .spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = path;
    }
}

fn reveal_in_explorer(path: &str) {
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("explorer")
            .arg(format!("/select,{path}"))
            .spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = path;
    }
}

fn open_session_log() {
    #[cfg(windows)]
    {
        use std::ffi::OsStr;
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::UI::Shell::ShellExecuteW;
        use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
        let path = warn::session_log_path();
        let file: Vec<u16> = OsStr::new(&path)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let verb: Vec<u16> = "open".encode_utf16().chain(std::iter::once(0)).collect();
        // SAFETY: both strings are NUL-terminated; all other pointers may be null.
        unsafe {
            ShellExecuteW(
                std::ptr::null_mut(),
                verb.as_ptr(),
                file.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                SW_SHOWNORMAL,
            );
        }
    }
}

/// Run watcher-first, session-on-hotkey.
pub fn run_popup() -> anyhow::Result<()> {
    let Some(_lock) = crate::single_instance::claim(r"Local\PDFSearchRunning") else {
        // A second launch must not steal the hotkey from the resident watcher.
        return Ok(());
    };
    if config::find_model_dir().is_none() {
        warn::warn_and_exit(
            "PDF Search",
            "model directory not found in the expected locations\n\
             (models/bge-m3-int8 next to the executable or in the working directory).\n\
             Set PDFSEARCH_MODEL_DIR to point at a bge-m3-int8 model folder.",
        );
    }
    let initial_session = std::env::var("PDFSEARCH_SHOW_ON_START").is_ok();
    cpui::run_in_background(PopupApp::root_options(), PopupApp::new(initial_session))
        .map_err(|e| anyhow::anyhow!("popup UI failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_unavailable_is_detected() {
        assert!(PopupApp::is_model_unavailable("failed to load ONNX model"));
        assert!(!PopupApp::is_model_unavailable("no matches for query"));
    }

    #[test]
    fn status_hint_lists_unready_stages() {
        let mut app = PopupApp::new(false);
        assert_eq!(
            app.pipeline_status_hint(),
            "preparing (model, reranker, index)…"
        );
        app.model_ready = Some(true);
        app.reranker_ready = Some(true);
        app.db_ready = Some(true);
        assert!(app.pipeline_hot());
        assert_eq!(app.pipeline_status_hint(), "idle");
    }

    #[test]
    fn search_requires_every_pipeline_stage_hot() {
        // Strict preparation: Search is available only when model, reranker
        // and index are all online. One missing stage keeps the gate closed.
        let mut app = PopupApp::new(false);
        assert!(!app.pipeline_hot());
        app.model_ready = Some(true);
        assert!(!app.pipeline_hot(), "reranker + index still preparing");
        app.reranker_ready = Some(true);
        assert!(!app.pipeline_hot(), "index still preparing");
        app.db_ready = Some(true);
        assert!(app.pipeline_hot());
        // A failed stage is not hot, even when it has reported.
        app.db_ready = Some(false);
        assert!(!app.pipeline_hot(), "failed index stage must block Search");
    }

    #[test]
    fn busy_flags_request_periodic_repaint() {
        let mut app = PopupApp::new(false);
        assert!(!app.wants_periodic_repaint());
        app.busy_search = true;
        assert!(app.wants_periodic_repaint());
        app.busy_search = false;
        app.busy_index = true;
        assert!(app.wants_periodic_repaint());
    }

    #[test]
    fn fresh_app_is_watcher_only() {
        let app = PopupApp::new(false);
        assert!(!app.watching);
        assert!(app.session.is_none());
    }
}
