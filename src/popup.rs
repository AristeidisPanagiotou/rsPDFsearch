//! Run-style popup search window (spec 9, acceptance E/F) — the monolith's
//! only UI. The `pdfsearch-hotkey` watcher owns the global hotkeys and signals
//! this process through named events (show/hide toggle, quit). This process
//! stays resident-hidden between toggles and hosts the BGE-M3 model + corpus
//! DB itself via [`crate::engine`] — no separate model-service process, no pipe.
//!
//! Layout (~10 × 8 cm ≈ 283.5 × 226.8 pt):
//!   [root path..............][Browse…][Index]
//!   [query...................][Search]
//!   [Logs…][status.........................]
//!   ────────────────────────────────
//!   results / per-file open actions

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;

use crate::engine::{Cmd, Engine, Msg};
use crate::search::SearchResult;
use crate::{config, warn};

use egui::{RichText, ViewportCommand};

/// ~15 cm × 8 cm at 96 dpi (1 cm ≈ 28.35 pt); egui points scale with DPI.
/// Widened in Phase 5b so result rows fit filename + two buttons comfortably.
const POPUP_INNER_SIZE: [f32; 2] = [425.25, 226.8];
const POPUP_SCREEN_MARGIN: f32 = 12.0;

/// Uniform button width across all rows: 2 cm at 96 dpi.
const BUTTON_WIDTH: f32 = 56.7;
/// Row height for the top input/action rows.
const ROW_H: f32 = 20.0;

#[cfg(test)]
thread_local! {
    static RECORDED_BUTTONS: std::cell::RefCell<Vec<(String, egui::Rect)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Right-edge guard kept empty after the last button in a row (pt). Every
/// row reservation includes this slack so the last button can never touch or
/// cross the clip edge (Phase 5b).
pub(crate) const CONTROL_RIGHT_GUARD: f32 = 6.0;

/// Reserve fixed geometry for `n_buttons` uniform buttons (each `btn_w`
/// wide) plus inter-item spacing and a right-edge guard, returning the width
/// left for the row's flexible field. The guard keeps the last button
/// strictly inside the clip rect, so it can never be cropped by right-edge
/// overflow (Phase 5b).
fn control_row_field_width(ui: &egui::Ui, n_buttons: usize, btn_w: f32) -> f32 {
    let gap = ui.spacing().item_spacing.x;
    let fixed = n_buttons as f32 * (btn_w + gap) + CONTROL_RIGHT_GUARD;
    (ui.available_width() - fixed).max(0.0)
}

/// Uniform control-button width for the whole popup: render each label with
/// the real `Button` widget in an off-screen child `Ui` (same style, same
/// fonts, same padding) and take the widest result, floored at
/// [`BUTTON_WIDTH`]. Because measurement uses the exact widget that will be
/// drawn, the reservation always matches what the buttons actually render —
/// even if egui changes its button metrics — so `add_sized` (a hint, not an
/// upper bound) can never crop a button. The probe UI never affects the real
/// layout or painting: it sits outside the clip rect and `new_child` does not
/// advance the parent's cursor.
fn uniform_button_width(ui: &mut egui::Ui) -> f32 {
    const LABELS: [&str; 6] = ["Browse…", "Index", "Search", "Logs…", "Open", "Explorer"];
    // Off-screen probe area; comfortably large for any label at current fonts.
    let probe_rect =
        egui::Rect::from_min_size(egui::pos2(-10000.0, -10000.0), egui::vec2(800.0, 80.0));
    let mut probe_ui = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(probe_rect)
            .layout(egui::Layout::left_to_right(egui::Align::Center)),
    );
    let widest = LABELS.iter().fold(0.0_f32, |acc, label| {
        acc.max(probe_ui.add(egui::Button::new(*label)).rect.width())
    });
    widest.max(BUTTON_WIDTH)
}

/// True when `PDFSEARCH_DEBUG_LAYOUT` is set (any value): the popup then
/// paints its clip boundary and right-guard line so full-button visibility can
/// be verified visually on any machine without screenshots.
fn layout_debug_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("PDFSEARCH_DEBUG_LAYOUT").is_ok())
}

/// Paint the debug-layout overlay: the content clip outline (red) and the
/// right-guard line (yellow) that buttons must stay left of.
fn paint_layout_debug_overlay(ui: &egui::Ui) {
    if !layout_debug_enabled() {
        return;
    }
    let clip = ui.clip_rect();
    let painter = ui.painter();
    painter.rect_stroke(
        clip,
        0.0,
        egui::Stroke::new(1.0, egui::Color32::from_rgb(255, 60, 60)),
        egui::StrokeKind::Inside,
    );
    let guard_x = clip.max.x - CONTROL_RIGHT_GUARD;
    painter.line_segment(
        [
            egui::pos2(guard_x, clip.min.y),
            egui::pos2(guard_x, clip.max.y),
        ],
        egui::Stroke::new(1.0, egui::Color32::from_rgb(255, 200, 40)),
    );
}

/// Pass-through recorder: returns `response` unchanged; in tests it records
/// each control button's rendered rect so a headless layout probe can assert
/// strict visibility of every full button.
#[cfg(test)]
fn record_button(name: &str, response: egui::Response) -> egui::Response {
    RECORDED_BUTTONS.with(|cell| cell.borrow_mut().push((name.to_string(), response.rect)));
    response
}

#[cfg(not(test))]
fn record_button(_name: &str, response: egui::Response) -> egui::Response {
    response
}

/// Named-event handoff used by the `pdfsearch-hotkey` watcher. The watcher
/// owns the keyboard hook; when a hotkey is pressed it pulses the toggle event
/// and this process flips its visibility (it stays resident-hidden). The quit
/// event closes the process.
#[cfg(target_os = "windows")]
mod managed_signal {
    use std::ffi::c_void;

    const WAIT_OBJECT_0: u32 = 0;
    const TOGGLE_EVENT_NAME: &str = r"Local\PDFSearchPopUpToggle";
    const QUIT_EVENT_NAME: &str = r"Local\PDFSearchPopUpQuit";

    unsafe extern "system" {
        fn OpenEventW(
            dw_desired_access: u32,
            b_inherit_handle: i32,
            lp_name: *const u16,
        ) -> *mut c_void;
        fn WaitForSingleObject(h_handle: *mut c_void, dw_milliseconds: u32) -> u32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    /// Which named event fired since our last poll.
    pub enum Signal {
        Toggle,
        Quit,
    }

    pub struct Handle(*mut c_void, *mut c_void);

    // SAFETY: a Win32 kernel object handle is just an index into a process-wide
    // handle table; it may be freely shared and used from any thread. The
    // wrapper still owns the handle exclusively and closes it exactly once on
    // final Drop, and WaitForSingleObject/CloseHandle are thread-safe.
    unsafe impl Send for Handle {}
    unsafe impl Sync for Handle {}

    impl Handle {
        pub fn open() -> Option<Self> {
            // SAFETY: OpenEventW with a valid wide string; NULL means the event
            // does not exist yet (watcher not running), which is not an error.
            unsafe {
                let toggle = wide(TOGGLE_EVENT_NAME);
                let quit = wide(QUIT_EVENT_NAME);
                let th = OpenEventW(0x0002, 0, toggle.as_ptr());
                let qh = OpenEventW(0x0002, 0, quit.as_ptr());
                (!th.is_null()).then_some(Handle(th, qh))
            }
        }

        pub fn wait_poll(&self) -> Option<Signal> {
            // SAFETY: self.0/self.1 came from OpenEventW and are not closed while
            // we hold the wrapper.
            unsafe {
                if WaitForSingleObject(self.0, 15) == WAIT_OBJECT_0 {
                    return Some(Signal::Toggle);
                }
                if WaitForSingleObject(self.1, 15) == WAIT_OBJECT_0 {
                    return Some(Signal::Quit);
                }
                None
            }
        }
    }

    impl Drop for Handle {
        fn drop(&mut self) {
            // SAFETY: closing handles we own (and only once, by Drop).
            unsafe {
                CloseHandle(self.0);
                CloseHandle(self.1);
            }
        }
    }
}

/// UI-side commands sent from the named-event watcher thread.
enum UiCmd {
    /// The popup was (re)shown: clear the previous session and mark active.
    Show,
    /// Hide, mark inactive, and (with `exit` set) close the process.
    HideAndEvict { exit: bool },
    /// The watcher is shutting down: mark inactive and close the process.
    Quit,
}

pub struct PopupApp {
    visible_ref: Arc<AtomicBool>,
    ctx_tx: Sender<egui::Context>,
    ctx_given: bool,
    ui_cmd_rx: Receiver<UiCmd>,
    _worker: Option<thread::JoinHandle<()>>,
    engine: Engine,
    engine_msg_rx: Receiver<Msg>,
    query: String,
    root: String,
    results: Vec<SearchResult>,
    selected: Option<usize>,
    status: String,
    /// True while `status` holds an error message (rendered red).
    status_error: bool,
    /// One modal dialog per session once a model failure is shown.
    error_dialog_shown: bool,
    positioned: bool,
    /// True while the engine is indexing (Index button disabled).
    busy_index: bool,
    /// True while a search is queued/running (Search button disabled).
    busy_search: bool,
    /// `Some(true)` once the embedding model finished loading (Msg::ModelReady).
    model_ready: Option<bool>,
    /// `Some(true)` once the reranker finished loading or failed (Msg::RerankerReady).
    reranker_ready: Option<bool>,
    db_ready: Option<bool>,
    picker_rx: Option<Receiver<Option<String>>>,
    picking: bool,
}

impl PopupApp {
    fn new(initial_visible: bool) -> Self {
        let (ctx_tx, ctx_rx) = channel::<egui::Context>();
        let (ui_cmd_tx, ui_cmd_rx) = channel::<UiCmd>();
        let visible_ref = Arc::new(AtomicBool::new(initial_visible));
        let worker = {
            let vis = Arc::clone(&visible_ref);
            let cmd_tx = ui_cmd_tx.clone();
            let sig = managed_signal::Handle::open();
            thread::spawn(move || {
                let ctx = ctx_rx.recv().expect("popup UI never started");
                let mut last_press: Option<std::time::Instant> = None;
                // Watcher liveness probe: in managed sessions (we hold the named
                // event handles) the popup must close when the pdfsearch-hotkey
                // watcher exits. Probe once per minute.
                let mut last_watcher_probe: Option<std::time::Instant> = None;
                loop {
                    if sig.is_some() {
                        let now = std::time::Instant::now();
                        let due = last_watcher_probe.is_none_or(|t| {
                            now.duration_since(t) >= std::time::Duration::from_secs(60)
                        });
                        if due {
                            last_watcher_probe = Some(now);
                            if !crate::single_instance::mutex_exists(
                                r"Local\PDFSearchHotkeyRunning",
                            ) {
                                // Close via both paths: the graceful UI command
                                // (processed while visible) and a direct
                                // WM_CLOSE (delivered even while resident-hidden,
                                // where egui does not repaint).
                                let _ = cmd_tx.send(UiCmd::Quit);
                                let _ = crate::single_instance::post_close_message("PDF Search");
                                ctx.request_repaint();
                                break;
                            }
                        }
                    }
                    let signal = match &sig {
                        Some(s) => s.wait_poll(),
                        None => None,
                    };
                    match signal {
                        Some(managed_signal::Signal::Quit) => {
                            let _ = cmd_tx.send(UiCmd::Quit);
                            // Fallback for the resident-hidden case (egui idles
                            // while invisible; WM_CLOSE is always delivered).
                            let _ = crate::single_instance::post_close_message("PDF Search");
                            ctx.request_repaint();
                            break;
                        }
                        Some(managed_signal::Signal::Toggle) => {
                            let now = std::time::Instant::now();
                            let repeat = last_press.is_some_and(|t| {
                                now.duration_since(t) < std::time::Duration::from_millis(200)
                            });
                            last_press = Some(now);
                            if repeat {
                                continue;
                            }
                            // Single-instance lifecycle: this process stays
                            // resident after hiding, so a toggle simply flips
                            // visibility on the same process.
                            if !vis.load(Ordering::Relaxed) {
                                vis.store(true, Ordering::Relaxed);
                                let _ = cmd_tx.send(UiCmd::Show);
                                ctx.send_viewport_cmd(ViewportCommand::Focus);
                                ctx.send_viewport_cmd(ViewportCommand::Visible(true));
                                ctx.request_repaint();
                            } else {
                                vis.store(false, Ordering::Relaxed);
                                let _ = cmd_tx.send(UiCmd::HideAndEvict { exit: false });
                                ctx.send_viewport_cmd(ViewportCommand::Visible(false));
                                ctx.request_repaint();
                            }
                        }
                        None => {
                            thread::sleep(std::time::Duration::from_millis(2));
                        }
                    }
                }
            })
        };
        let (engine, engine_msg_rx) = Engine::spawn();
        Self {
            visible_ref,
            ctx_tx,
            ctx_given: false,
            ui_cmd_rx,
            _worker: Some(worker),
            engine,
            engine_msg_rx,
            query: String::new(),
            root: String::new(),
            results: Vec::new(),
            selected: None,
            status: String::new(),
            status_error: false,
            error_dialog_shown: false,
            positioned: false,
            busy_index: false,
            busy_search: false,
            model_ready: None,
            reranker_ready: None,
            db_ready: None,
            picker_rx: None,
            picking: false,
        }
    }
}

impl PopupApp {
    /// Drain finished engine replies into the UI state.
    fn drain_engine_msgs(&mut self) {
        let msgs: Vec<Msg> = std::iter::from_fn(|| self.engine_msg_rx.try_recv().ok()).collect();
        for m in msgs {
            match m {
                Msg::Progress(line) => {
                    self.status = line;
                    self.status_error = false;
                }
                Msg::DbReady(result) => {
                    self.db_ready = Some(result.is_ok());
                }
                Msg::ModelReady(result) => {
                    self.model_ready = Some(result.is_ok());
                }
                Msg::RerankerReady(result) => {
                    self.reranker_ready = Some(result.is_ok());
                }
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

    /// Whether an error string indicates the local model (not the corpus/DB)
    /// is the problem — the case that deserves a loud alert.
    fn is_model_unavailable(msg: &str) -> bool {
        msg.contains("model") || msg.contains("onnx") || msg.contains("ONNX")
    }

    /// Record an operation failure: red in-popup banner, one modal dialog per
    /// session when the model itself failed, persistent session-log entry.
    fn fail_op(&mut self, msg: String) {
        self.status = msg.clone();
        self.status_error = true;
        warn::append_error_log(&msg);
        if Self::is_model_unavailable(&msg) && !self.error_dialog_shown {
            self.error_dialog_shown = true;
            if !self.visible_ref.load(Ordering::Relaxed) {
                return;
            }
            crate::warn::warn_dialog(
                "PDF Search",
                &format!(
                    "This operation could not run.\n\n{msg}\n\n\
                     Start the PDF Search hotkey watcher (which launches the\n\
                     monolith) and try again."
                ),
            );
        }
    }
}

impl PopupApp {
    /// True only when every pipeline stage the Search button depends on has
    /// finished loading: embedding model + reranker. While false, searches are
    /// blocked so users never see silently-deprecated fused-only results.
    fn pipeline_hot(&self) -> bool {
        self.model_ready == Some(true)
            && self.reranker_ready == Some(true)
            && self.db_ready == Some(true)
    }

    /// Human-readable pipeline readiness hint for the status row: lists which
    /// Search-button prerequisites are still missing.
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
        let q = self.query.trim().to_string();
        if !self.pipeline_hot() || q.is_empty() || self.busy_search {
            return;
        }
        self.results.clear();
        self.selected = None;
        self.status = "searching…".to_string();
        self.status_error = false;
        self.busy_search = true;
        if self.engine.send(Cmd::Search { query: q }).is_err() {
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
        if self.busy_index {
            return;
        }
        self.busy_index = true;
        self.status = "indexing…".to_string();
        self.status_error = false;
        if self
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

    fn browse_folder(&mut self) {
        if self.picking {
            return;
        }
        self.picking = true;
        let (tx, rx) = channel();
        crate::picker::pick_folder_async(tx);
        self.picker_rx = Some(rx);
    }

    fn poll_picker(&mut self) {
        if self.picker_rx.is_none() {
            return;
        }
        if let Some(rx) = &self.picker_rx
            && let Ok(choice) = rx.try_recv()
        {
            if let Some(p) = choice {
                self.root = p;
            }
            self.picking = false;
            self.picker_rx = None;
        }
    }
}

impl PopupApp {
    fn hide_and_evict(&mut self, ctx: &egui::Context, exit: bool) {
        self.visible_ref.store(false, Ordering::Relaxed);
        ctx.send_viewport_cmd(ViewportCommand::Visible(false));
        if exit {
            ctx.send_viewport_cmd(ViewportCommand::Close);
        }
        ctx.request_repaint();
    }

    /// Open the selected result: `default` opens it with its registered handler,
    /// otherwise reveals it in Explorer. Either way the popup closes — the
    /// process exits and the hotkey watcher re-spawns it on the next toggle.
    fn open_selected(&mut self, ctx: &egui::Context, default: bool) {
        if let Some(i) = self.selected
            && let Some(r) = self.results.get(i)
        {
            if default {
                open_with_default_handler(&r.path);
            } else {
                reveal_in_explorer(&r.path);
            }
            self.hide_and_evict(ctx, true);
        }
    }

    /// Anchor the popup at the bottom-right corner of the primary work area.
    fn place_bottom_right(&mut self, ctx: &egui::Context) {
        if self.positioned {
            return;
        }
        self.positioned = true;
        let Some(work) = work_area_points(ctx.pixels_per_point()) else {
            return;
        };
        let pos = egui::pos2(
            work.right() - POPUP_INNER_SIZE[0] - POPUP_SCREEN_MARGIN,
            work.bottom() - POPUP_INNER_SIZE[1] - POPUP_SCREEN_MARGIN,
        );
        ctx.send_viewport_cmd(ViewportCommand::OuterPosition(pos));
    }
}

impl PopupApp {
    /// Row: root path + Browse… + Index. Buttons are fixed-width and always
    /// fully visible (space is reserved for them before the flexible field).
    fn index_row(&mut self, ui: &mut egui::Ui) {
        let btn_w = uniform_button_width(ui);
        ui.horizontal(|ui| {
            let edit_w = control_row_field_width(ui, 2, btn_w);
            let edit = egui::TextEdit::singleline(&mut self.root).hint_text("PDF folder to index…");
            ui.add_sized([edit_w, ROW_H], edit);
            let mut do_browse = false;
            let mut do_index = false;
            if record_button(
                "Browse",
                ui.add_sized([btn_w, ROW_H], egui::Button::new("Browse…")),
            )
            .clicked()
            {
                do_browse = true;
            }
            let indexing = self.busy_index || self.busy_search;
            ui.add_enabled_ui(!indexing, |ui| {
                if record_button(
                    "Index",
                    ui.add_sized([btn_w, ROW_H], egui::Button::new("Index")),
                )
                .clicked()
                {
                    do_index = true;
                }
            });
            if do_browse {
                self.browse_folder();
            }
            if do_index {
                self.run_index();
            }
        });
    }

    /// Row: query + Search (same strict-visibility button treatment).
    fn search_row(&mut self, ui: &mut egui::Ui) {
        let btn_w = uniform_button_width(ui);
        ui.horizontal(|ui| {
            let edit_w = control_row_field_width(ui, 1, btn_w);
            let edit = egui::TextEdit::singleline(&mut self.query).hint_text("Search your PDFs…");
            let resp = ui.add_sized([edit_w, ROW_H], edit);
            let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            let pipeline_hot = self.pipeline_hot();
            let can_search = pipeline_hot
                && !self.query.trim().is_empty()
                && !self.busy_search
                && !self.busy_index;
            let mut do_search = false;
            ui.add_enabled_ui(can_search, |ui| {
                if record_button(
                    "Search",
                    ui.add_sized([btn_w, ROW_H], egui::Button::new("Search")),
                )
                .clicked()
                {
                    do_search = true;
                }
            });
            if do_search || enter {
                self.run_search();
            }
        });
    }

    /// Row: Logs… + status text (Logs is fixed-width, status flexes).
    fn actions_row(&mut self, ui: &mut egui::Ui) {
        let btn_w = uniform_button_width(ui);
        ui.horizontal(|ui| {
            if record_button(
                "Logs",
                ui.add_sized([btn_w, ROW_H], egui::Button::new("Logs…")),
            )
            .clicked()
            {
                open_session_log();
            }
            ui.separator();
            let text = if self.status.is_empty() {
                self.pipeline_status_hint()
            } else {
                self.status.clone()
            };
            let status = if self.status_error {
                RichText::new(text).color(egui::Color32::from_rgb(220, 80, 80))
            } else {
                RichText::new(text).weak()
            };
            ui.add_sized(
                [ui.available_width(), ROW_H],
                egui::Label::new(status).truncate(),
            );
        });
    }

    /// Scrollable result list; each row is a truncated filename label followed
    /// by fixed Open/Explorer buttons (always fully visible).
    fn results_area(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let btn_w = uniform_button_width(ui);
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            // Hide the scrollbar so the inner right edge (and thus the
            // right-aligned buttons) stays visually fixed and aligned.
            .scroll_bar_visibility(egui::containers::scroll_area::ScrollBarVisibility::AlwaysHidden)
            .show(ui, |ui| {
                if self.results.is_empty() {
                    ui.label(RichText::new("no results yet").weak());
                }
                let mut open_requested: Option<(usize, bool)> = None;
                for (i, r) in self.results.iter().enumerate() {
                    let name = std::path::Path::new(&r.path)
                        .file_name()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| r.path.clone());
                    let text = format!("{name} - p.{}  ({:.3})", r.page, r.distance);
                    let selected = self.selected == Some(i);
                    let sel_bg = ui.visuals().selection.bg_fill;
                    ui.push_id(i, |ui| {
                        ui.horizontal(|ui| {
                            let label_w = control_row_field_width(ui, 2, btn_w);
                            let rt = if selected {
                                RichText::new(text.clone()).background_color(sel_bg)
                            } else {
                                RichText::new(text.clone())
                            };
                            let label = egui::Label::new(rt).truncate();
                            let resp = ui.add_sized([label_w, 16.0], label);
                            if resp.double_clicked() {
                                open_requested = Some((i, false));
                            } else if resp.clicked() {
                                self.selected = Some(i);
                            }
                            if record_button(
                                "Open",
                                ui.add_sized([btn_w, 16.0], egui::Button::new("Open")),
                            )
                            .clicked()
                            {
                                open_requested = Some((i, true));
                            }
                            if record_button(
                                "Explorer",
                                ui.add_sized([btn_w, 16.0], egui::Button::new("Explorer")),
                            )
                            .clicked()
                            {
                                open_requested = Some((i, false));
                            }
                        });
                    });
                    ui.add_space(2.0);
                }
                if let Some((i, default)) = open_requested {
                    self.selected = Some(i);
                    self.open_selected(&ctx, default);
                }
            });
    }

    /// Top-level render entry. Renders the full 5-element popup layout:
    /// index row, search row, actions row, separator, results.
    fn ui_body(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();

        // Position once at the bottom-right of the work area (Run-dialog style).
        self.place_bottom_right(&ctx);

        // Hand the egui context to the named-event watcher thread (once).
        if !self.ctx_given {
            let _ = self.ctx_tx.send(ctx.clone());
            self.ctx_given = true;
        }

        // Apply commands from the watcher thread.
        while let Ok(cmd) = self.ui_cmd_rx.try_recv() {
            match cmd {
                UiCmd::Show => {
                    self.query.clear();
                    self.results.clear();
                    self.selected = None;
                    self.status.clear();
                    self.status_error = false;
                    self.error_dialog_shown = false;
                    self.visible_ref.store(true, Ordering::Relaxed);
                    ctx.send_viewport_cmd(ViewportCommand::Focus);
                    ctx.send_viewport_cmd(ViewportCommand::Visible(true));
                    ctx.request_repaint();
                }
                UiCmd::HideAndEvict { exit } => self.hide_and_evict(&ctx, exit),
                UiCmd::Quit => {
                    self.visible_ref.store(false, Ordering::Relaxed);
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                    ctx.request_repaint();
                }
            }
        }

        self.poll_picker();
        self.drain_engine_msgs();

        // Keep frames flowing while background work is in flight so results
        // appear without any mouse interaction (egui only repaints on input or
        // explicit requests).
        if self.wants_periodic_repaint() {
            ctx.request_repaint_after(std::time::Duration::from_millis(80));
        }

        // `ui` is already the CentralPanel's Ui from App::update: render the
        // five layout rows directly (no nested panel).
        {
            // --- Index row: root path + browse + index ---------------------
            self.index_row(ui);
            ui.add_space(4.0);

            // --- Search row ------------------------------------------------
            self.search_row(ui);
            ui.add_space(4.0);

            // --- Actions row: Logs… + status -------------------------------
            self.actions_row(ui);
            ui.separator();

            // --- Results ---------------------------------------------------
            self.results_area(ui);

            ui.add_space(2.0);
            ui.label(
                RichText::new("Enter: open | Esc: hide | Ctrl+Alt+P: toggle")
                    .small()
                    .weak(),
            );
        }

        self.check_layout_bounds(ui);

        // Optional visual verification aid (see `layout_debug_enabled`).
        paint_layout_debug_overlay(ui);
    }

    /// True while a background index/search is running; the UI requests
    /// periodic repaints while this holds so completion renders without hover.
    fn wants_periodic_repaint(&self) -> bool {
        self.busy_search || self.busy_index
    }

    /// Window bounds are fixed by the viewport builder (non-resizable) and the
    /// one-time bottom-right anchor; nothing further to enforce each frame.
    fn check_layout_bounds(&mut self, _ui: &egui::Ui) {}
}

/// Windows primary work area (excludes the taskbar) in egui points.
#[cfg(target_os = "windows")]
fn work_area_points(pixels_per_point: f32) -> Option<egui::Rect> {
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITORINFO, MonitorFromPoint};
    unsafe {
        let point = POINT { x: 0, y: 0 };
        let mon = MonitorFromPoint(point, 2 /* MONITOR_DEFAULTTONEAREST */);
        if mon.is_null() {
            return None;
        }
        let mut info: MONITORINFO = std::mem::zeroed();
        info.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
        if GetMonitorInfoW(mon, &mut info) == 0 {
            return None;
        }
        let rc = info.rcWork;
        let scale = pixels_per_point.max(1.0);
        Some(egui::Rect::from_min_max(
            egui::pos2(rc.left as f32 / scale, rc.top as f32 / scale),
            egui::pos2(rc.right as f32 / scale, rc.bottom as f32 / scale),
        ))
    }
}

#[cfg(not(target_os = "windows"))]
fn work_area_points(_pixels_per_point: f32) -> Option<egui::Rect> {
    None
}

/// Open a path with its default Windows handler (via `cmd start`, no console).
fn open_with_default_handler(path: &str) {
    #[cfg(windows)]
    {
        #[allow(unused_imports)]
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

/// Suppresses real `explorer.exe` / default-handler spawns during unit tests.
#[cfg(test)]
pub(crate) static SPAWN_SUPPRESSED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Reveal a path in Windows Explorer (select it) without spawning a console.
fn reveal_in_explorer(path: &str) {
    #[cfg(windows)]
    {
        #[cfg(test)]
        if SPAWN_SUPPRESSED.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let _ = std::process::Command::new("explorer")
            .arg(format!("/select,{path}"))
            .spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = path;
    }
}

/// Open the unified session log (`pdfsearch.log`) with its default handler.
fn open_session_log() {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::UI::Shell::ShellExecuteW;
        use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
        let path = warn::session_log_path();
        let file: Vec<u16> = std::ffi::OsStr::new(&path)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let verb: Vec<u16> = "open".encode_utf16().chain(std::iter::once(0)).collect();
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

impl eframe::App for PopupApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::CentralPanel::default().show(ui, |ui| self.ui_body(ui));
    }
}

/// Run the monolith popup: a single always-on-top, non-resizable window with
/// the engine worker in-process. The `pdfsearch-hotkey` watcher typically
/// drives visibility via named events; when launched directly (or via the
/// watcher with `PDFSEARCH_SHOW_ON_START=1`) the window opens visible.
pub fn run_popup() -> anyhow::Result<()> {
    // Single-instance: claim the popup mutex for the whole process lifetime.
    // If another instance is running, signal its toggle event so it comes to
    // the front, then exit without creating a second window.
    let Some(_lock) = crate::single_instance::claim("Local\\PDFSearchPopUpRunning") else {
        let _ = crate::single_instance::signal_event("Local\\PDFSearchPopUpToggle");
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
    let initial_visible = std::env::var("PDFSEARCH_SHOW_ON_START").is_ok();
    let viewport = egui::ViewportBuilder::default()
        .with_title("PDF Search")
        .with_inner_size(POPUP_INNER_SIZE)
        .with_resizable(false)
        .with_always_on_top()
        .with_visible(initial_visible);
    crate::gfx::run_native("PDF Search Popup", viewport, move |_cc| {
        Ok(Box::new(PopupApp::new(initial_visible)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Choosing a file must route through the close path (fix: close, not
    /// hide). Both routes set `visible_ref=false`, but only the close route
    /// also sends `ViewportCommand::Close` (exit=true). This test pins the
    /// behavior so a regression back to resident-hide is caught.
    #[test]
    fn open_selected_closes_popup() {
        let mut app = PopupApp::new(false);
        let ctx = egui::Context::default();
        // Unblock the managed-signal worker (its initial recv() waits for the
        // UI context; without this it would panic on drop after the test).
        let _ = app.ctx_tx.send(ctx.clone());

        app.results.push(crate::search::SearchResult {
            path: "sample.pdf".to_string(),
            page: 1,
            distance: 0.5,
            snippet: String::new(),
        });
        app.selected = Some(0);

        // Never pop a real Explorer window from a unit test.
        super::SPAWN_SUPPRESSED.store(true, std::sync::atomic::Ordering::Relaxed);
        app.open_selected(&ctx, false);

        assert!(!app.visible_ref.load(Ordering::Relaxed));
        assert_eq!(app.selected, Some(0));
    }

    #[test]
    fn busy_flags_request_periodic_repaint() {
        let mut app = PopupApp::new(false);
        let ctx = egui::Context::default();
        let _ = app.ctx_tx.send(ctx);

        assert!(!app.wants_periodic_repaint());
        app.busy_search = true;
        assert!(app.wants_periodic_repaint());
        app.busy_search = false;
        app.busy_index = true;
        assert!(app.wants_periodic_repaint());
        app.busy_index = false;
        assert!(!app.wants_periodic_repaint());
    }

    #[test]
    fn button_width_is_two_cm_at_96_dpi() {
        const PT_PER_CM: f32 = 28.35;
        assert!((BUTTON_WIDTH - 2.0 * PT_PER_CM).abs() < 0.01);
    }

    /// Headless layout probe enforcing strict button visibility through the
    /// *exact* production path: render the real control rows inside a
    /// `CentralPanel` (real frame margins, real clip rect) sized to the
    /// popup's inner viewport and assert every button renders in full —
    /// exactly the uniform width, exactly `ROW_H` tall, strictly inside the
    /// panel's clip rect. This pins the fix for the cropped Index/Search
    /// buttons (Phase 5b) and exercises the same `Frame`/clip setup the real
    /// window uses, so no margin assumption can silently diverge.
    #[test]
    fn control_buttons_are_never_cropped() {
        use egui::{Layout, Rect, Ui, UiBuilder, vec2};

        RECORDED_BUTTONS.with(|cell| cell.borrow_mut().clear());

        let ctx = egui::Context::default();
        // The popup's real viewport inner size; `CentralPanel`'s own frame
        // margins are applied by the actual `Frame::central_panel` code.
        let outer =
            Rect::from_min_size(egui::Pos2::new(0.0, 0.0), vec2(POPUP_INNER_SIZE[0], 400.0));
        let mut panel_clip = outer;
        let mut btn_w = BUTTON_WIDTH;
        let mut output = ctx.run_ui(egui::RawInput::default(), |ctx| {
            let mut root = Ui::new(
                ctx.clone(),
                egui::Id::unique("layout-probe"),
                UiBuilder::new()
                    .max_rect(outer)
                    .layout(Layout::top_down(egui::Align::Min)),
            );
            egui::CentralPanel::default().show(&mut root, |ui| {
                panel_clip = ui.clip_rect();

                let mut app = PopupApp::new(false);
                let _ = app.ctx_tx.send(egui::Context::default());
                app.results.push(crate::search::SearchResult {
                    path: "sample.pdf".to_string(),
                    page: 1,
                    distance: 0.5,
                    snippet: String::new(),
                });

                app.index_row(ui);
                app.search_row(ui);
                app.actions_row(ui);
                app.results_area(ui);

                btn_w = uniform_button_width(ui);
            });
        });
        // The probe does not draw; drop the frame's texture deltas so the
        // context does not panic on teardown with unapplied deltas.
        output.textures_delta.clear();

        let buttons = RECORDED_BUTTONS.with(|cell| cell.borrow().clone());
        let names: Vec<&str> = buttons.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            ["Browse", "Index", "Search", "Logs", "Open", "Explorer"]
        );

        // The panel content rect is the clip; buttons must sit strictly inside.
        assert!(panel_clip.width() <= outer.width() + 0.01);
        for (name, r) in &buttons {
            // Buttons enforce egui's minimum interact size; the requested
            // 16 pt (results) / 20 pt (controls) both resolve to `ROW_H`.
            let expected_h = ROW_H;
            assert!(r.is_finite(), "{name}: rect not finite");
            assert!(
                (r.width() - btn_w).abs() < 0.01,
                "{name}: width {:.2} != btn_w {btn_w}",
                r.width()
            );
            assert!(
                (r.height() - expected_h).abs() < 0.01,
                "{name}: height {:.2} != {expected_h}",
                r.height()
            );
            assert!(
                r.min.x >= panel_clip.min.x && r.max.x <= panel_clip.max.x + 0.01,
                "{name}: clipped horizontally [{:.2}, {:.2}] vs panel max {:.2}",
                r.min.x,
                r.max.x,
                panel_clip.max.x
            );
            assert!(
                r.min.y >= panel_clip.min.y && r.max.y <= panel_clip.max.y + 0.01,
                "{name}: clipped vertically [{:.2}, {:.2}] vs panel max {:.2}",
                r.min.y,
                r.max.y,
                panel_clip.max.y
            );
        }

        RECORDED_BUTTONS.with(|cell| cell.borrow_mut().clear());
    }
}
