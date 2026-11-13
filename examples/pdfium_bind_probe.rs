use pdfium_render::prelude::*;

fn main() {
    let p = std::path::Path::new("target/debug/pdfium.dll");
    match Pdfium::bind_to_library(p) {
        Ok(_) => println!("BIND OK"),
        Err(e) => println!("BIND ERR: {e:#}"),
    }
}
