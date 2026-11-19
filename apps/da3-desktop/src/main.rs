mod app;
mod job;
mod scene;

use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn desktop_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../outputs/desktop")
}

fn viewer_executable() -> PathBuf {
    desktop_dir().join("tools/rerun-0.24.1")
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match args.as_slice() {
        [] => app::launch(),
        [command, input, output] if command == "record" => {
            scene::save(Path::new(input), Path::new(output))
        }
        [command, recording] if command == "open" => {
            scene::open(Path::new(recording), &viewer_executable())
        }
        _ => Err("Usage: da3-desktop [record <viewer.json> <scene.rrd> | open <scene.rrd>]".into()),
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
