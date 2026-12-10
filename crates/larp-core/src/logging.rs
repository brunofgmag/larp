//! One tracing setup for every binary.
//!
//! Filter with `LARP_LOG` (falls back to `RUST_LOG`), e.g.
//! `LARP_LOG=larp_loader=trace,info`. A plain release build logs info
//! and above whatever the filter asks for; a build with the `diagnostics`
//! feature can log every level and by default logs the layer's own debug
//! lines too.
//!
//! # Levels
//!
//! - `error`: something failed and has consequences the layer cannot
//!   cover (the device is removed, a call with no fallback fails).
//! - `warn`: something went wrong or is not supported and the layer fell
//!   back in a way that may show (a feature refused, a file missing, a view
//!   left null). Once per kind, with a count if it repeats; never for an
//!   expected event.
//! - `info`, what a release build shows: what is running (build, console,
//!   title, device, the settings and switches in effect, the upscaler),
//!   milestones (the world is running, the title exited), and the periodic
//!   frame line with the presents' timing. A few dozen lines at the start,
//!   then a few lines each report.
//! - `debug`, what a diagnostics build shows: the periodic reports of
//!   counters, once-per-kind notes, the debugging switches' states, and
//!   events that come at most a few hundred times a run.
//! - `trace`: one line per object, call or frame beyond that; shown only
//!   when `LARP_LOG` asks for it.
//!
//! # Form
//!
//! - A message starts with its subject and a colon (`copy queue: ...`,
//!   `pipelines: ...`): the thing it is about, in plain words, not the
//!   module, which the target already names.
//! - Then what happened, in plain words. A report says what it counts and
//!   over what (`per frame`, `since the last line`).
//! - Every number has a label and a unit (`sent 12.3 MB/frame`,
//!   `waited 0.4 ms`); identifiers are fields (`hash=...`).
//! - No history and no commentary: no "as before", run names, or why the
//!   code is as it is. That is for comments.
//! - A count that shows a wrong premise when it is not 0 says `expected 0`.
//! - A long report continues on lines indented two spaces; no line much
//!   past 200 characters.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use tracing_subscriber::{EnvFilter, Layer};
use tracing_subscriber::filter::{LevelFilter, dynamic_filter_fn};
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

/// The filter without `LARP_LOG`: info, and in a diagnostics build the
/// debug lines of the layer's own crates (every target starting `larp`).
const DEFAULT: &str = if cfg!(feature = "diagnostics") {
    "info,larp=debug"
} else {
    "info"
};

static LOG_FILE: OnceLock<Mutex<File>> = OnceLock::new();

#[derive(Clone, Copy)]
struct FileSink;

struct FileWriter;

impl<'a> MakeWriter<'a> for FileSink {
    type Writer = FileWriter;

    fn make_writer(&'a self) -> Self::Writer {
        FileWriter
    }
}

impl Write for FileWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if let Some(lock) = LOG_FILE.get() {
            let mut file = lock.lock().unwrap_or_else(|e| e.into_inner());
            let _ = file.write_all(buf);
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if let Some(lock) = LOG_FILE.get() {
            let mut file = lock.lock().unwrap_or_else(|e| e.into_inner());
            let _ = file.flush();
        }
        Ok(())
    }
}

/// Rotates an existing `path` to `<path>.old` and opens `path` for writing.
/// Relies on `std::fs::rename` directly (atomic overwrite via `MoveFileExW`
/// with `MOVEFILE_REPLACE_EXISTING` on Windows) without preemptively deleting
/// `<path>.old`. Returns `(file, rotated)`: if rotation fails (e.g. a file is
/// locked or `<path>.old` cannot be replaced), falls back to appending without
/// truncating (`rotated == false`) so the previous run's log is never lost.
fn open_rotated(path: &Path) -> std::io::Result<(File, bool)> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut old = path.as_os_str().to_os_string();
    old.push(".old");
    let rotated = match std::fs::rename(path, PathBuf::from(old)) {
        Ok(()) => true,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
        Err(_) => false,
    };
    let file = if rotated {
        OpenOptions::new().create(true).write(true).truncate(true).open(path)?
    } else {
        OpenOptions::new().create(true).append(true).open(path)?
    };
    Ok((file, rotated))
}

/// Resolves the Wine log file target from `LARP_LOG_FILE` and `default_path`.
/// `0`/`off`/`none` disables; unset, empty, or `1`/`on` uses `default_path`;
/// any other value overrides the path.
fn log_file_target(env: Option<&str>, default_path: &Path) -> Option<PathBuf> {
    match env.map(str::trim) {
        None => Some(default_path.to_path_buf()),
        Some(t) if t.is_empty() || t == "1" || t.eq_ignore_ascii_case("on") => {
            Some(default_path.to_path_buf())
        }
        Some(t) if t == "0" || t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("none") => None,
        Some(t) => Some(PathBuf::from(t)),
    }
}

/// Starts mirroring all `tracing` events into `default_path` (rotating any
/// previous file to `<path>.old`), unless `LARP_LOG_FILE=0`/`off`/`none`.
/// Returns `(path, rotated)` where `rotated == false` indicates rotation failed
/// and the file was opened in append mode without truncating.
pub fn log_to_file(default_path: &Path) -> Option<(PathBuf, bool)> {
    let env = std::env::var("LARP_LOG_FILE").ok();
    let target = log_file_target(env.as_deref(), default_path)?;
    let (file, rotated) = match open_rotated(&target) {
        Ok(opened) => opened,
        Err(e) => {
            eprintln!("larp: failed to open log file {}: {e}", target.display());
            return None;
        }
    };
    let _ = LOG_FILE.set(Mutex::new(file));
    Some((target, rotated))
}

pub fn init() {
    let filter = filter(
        std::env::var("LARP_LOG").ok(),
        std::env::var("RUST_LOG").ok(),
    );
    let _ = tracing_subscriber::registry()
        .with(CAP)
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_writer(std::io::stderr),
        )
        .with(
            tracing_subscriber::fmt::layer()
                .with_ansi(false)
                .with_target(true)
                .with_writer(FileSink)
                .with_filter(dynamic_filter_fn(|_, _| LOG_FILE.get().is_some())),
        )
        .try_init();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_rotated_moves_previous_log_to_old() {
        let dir = std::env::temp_dir().join(format!("larp-log-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("larp.log");
        let old = dir.join("larp.log.old");

        {
            let (mut f, rotated) = open_rotated(&path).unwrap();
            assert!(rotated);
            writeln!(f, "run-1").unwrap();
        }
        assert_eq!(std::fs::read_to_string(&path).unwrap().trim(), "run-1");
        assert!(!old.exists());

        {
            let (mut f, rotated) = open_rotated(&path).unwrap();
            assert!(rotated);
            writeln!(f, "run-2").unwrap();
        }
        assert_eq!(std::fs::read_to_string(&old).unwrap().trim(), "run-1");
        assert_eq!(std::fs::read_to_string(&path).unwrap().trim(), "run-2");

        // Third run verifies replacing an already-existing `.old` file directly via rename.
        {
            let (mut f, rotated) = open_rotated(&path).unwrap();
            assert!(rotated);
            writeln!(f, "run-3").unwrap();
        }
        assert_eq!(std::fs::read_to_string(&old).unwrap().trim(), "run-2");
        assert_eq!(std::fs::read_to_string(&path).unwrap().trim(), "run-3");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_rotated_appends_instead_of_truncating_when_rename_fails() {
        let dir = std::env::temp_dir().join(format!("larp-log-fail-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("larp.log");
        let old = dir.join("larp.log.old");

        {
            let (mut f, rotated) = open_rotated(&path).unwrap();
            assert!(rotated);
            writeln!(f, "run-1").unwrap();
        }
        // Block rotation with a non-empty directory at `<path>.old`.
        std::fs::create_dir_all(old.join("blocker")).unwrap();
        {
            let (mut f, rotated) = open_rotated(&path).unwrap();
            assert!(!rotated);
            writeln!(f, "run-2").unwrap();
        }
        let contents = std::fs::read_to_string(&path).unwrap();
        assert!(contents.contains("run-1"), "previous log lost: {contents}");
        assert!(contents.contains("run-2"), "new log missing: {contents}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn log_file_target_parses_defaults_disables_and_paths() {
        let def = Path::new("data/larp.log");
        assert_eq!(log_file_target(None, def), Some(def.to_path_buf()));
        assert_eq!(log_file_target(Some("  "), def), Some(def.to_path_buf()));
        assert_eq!(log_file_target(Some(" 1 "), def), Some(def.to_path_buf()));
        assert_eq!(log_file_target(Some("on"), def), Some(def.to_path_buf()));
        assert_eq!(log_file_target(Some(" 0 "), def), None);
        assert_eq!(log_file_target(Some("OFF"), def), None);
        assert_eq!(log_file_target(Some("none"), def), None);
        assert_eq!(log_file_target(Some("custom.log"), def), Some(PathBuf::from("custom.log")));
    }
}

/// The filter `LARP_LOG`'s value asks for, else `RUST_LOG`'s, else
/// [`DEFAULT`]. Surrounding whitespace goes, as cmd keeps it (`set
/// LARP_LOG=info && ...` stores `"info "`, which the filter would read as a
/// target named `info `), and an empty value is as unset (the filter reads
/// it as no level at all, not even errors).
fn filter(larp: Option<String>, rust: Option<String>) -> EnvFilter {
    [larp, rust]
        .into_iter()
        .flatten()
        .map(|v| v.trim().to_owned())
        .find(|v| !v.is_empty())
        .and_then(|v| EnvFilter::try_new(v).ok())
        .unwrap_or_else(|| EnvFilter::new(DEFAULT))
}

#[cfg(test)]
mod filter_tests {
    use super::{DEFAULT, filter};
    use tracing_subscriber::filter::LevelFilter;

    fn read(larp: Option<&str>, rust: Option<&str>) -> String {
        filter(larp.map(str::to_owned), rust.map(str::to_owned)).to_string()
    }

    #[test]
    fn an_empty_value_is_as_unset() {
        assert_eq!(read(Some(""), None), DEFAULT);
        assert_eq!(read(Some("  "), None), DEFAULT);
        assert_eq!(read(Some(""), Some("warn")), "warn");
        let off = filter(Some(String::new()), None).max_level_hint();
        assert_ne!(
            off,
            Some(LevelFilter::OFF),
            "an empty LARP_LOG must not silence every line"
        );
    }

    #[test]
    fn the_spaces_cmd_keeps_are_not_part_of_the_filter() {
        assert_eq!(read(Some("info "), None), "info");
        assert_eq!(
            read(Some("larp_loader=trace,info "), None),
            "larp_loader=trace,info"
        );
        assert_eq!(read(None, Some(" debug\r")), "debug");
    }

    #[test]
    fn larp_log_wins_over_rust_log() {
        assert_eq!(read(Some("warn"), Some("trace")), "warn");
        assert_eq!(read(None, Some("trace")), "trace");
        assert_eq!(read(None, None), DEFAULT);
    }
}
