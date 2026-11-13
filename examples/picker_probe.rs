//! Probe binary: opens the native folder picker once and prints the result.
//! Useful to validate the picker in isolation, without the egui app.
//! In headless sessions the dialog may return `None` (cancel) or stay open.

fn main() {
    println!("opening folder picker…");
    let result = pdfsearch_rs::picker::pick_folder_blocking();
    println!("picker returned: {result:?}");
}
