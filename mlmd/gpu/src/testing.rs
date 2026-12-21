//! What the device tests of this repository's crates do on a machine without
//! a device. libtest counts a test that returned early among the passed ones
//! and hides what it printed, so a skipped test says so past the capture, on
//! the process's own stderr, where the log of a plain `cargo test` shows it.
use crate::device_count;
use std::collections::BTreeSet;
use std::io::Write;
use std::sync::Mutex;

/// How every line of a skipped test starts; `.github/workflows/mlmd.yml`
/// counts the lines that hold it.
pub const SKIPPED: &str = "SKIPPED DEVICE TEST";

/// Whether the calling test has a device to run on. Without one, the test is
/// named among the skipped ([`skip`]) and must return. A test may ask more
/// than once.
///
/// # Panics
///
/// When there is no device and `OMNIMD_REQUIRE_GPU` is set, and when the
/// driver fails in any other way than by having no device: that is a failure
/// and not a reason to skip, as is a device that does not open afterwards.
pub fn device_or_skip() -> bool {
    match device_count() {
        Ok(0) if std::env::var_os("OMNIMD_REQUIRE_GPU").is_some() => {
            panic!("OMNIMD_REQUIRE_GPU is set but there is no CUDA device")
        }
        Ok(0) => {
            skip("no CUDA device");
            false
        }
        Ok(_) => true,
        Err(error) => panic!("the CUDA driver fails: {error}"),
    }
}

/// Names the calling test among the skipped ones, once, with their number in
/// this test binary so far.
pub fn skip(reason: &str) {
    static NAMES: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
    // libtest runs each test on a thread of the test's name.
    let thread = std::thread::current();
    let test = thread.name().unwrap_or("(unnamed thread)");
    let mut names = NAMES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if !names.insert(test.to_string()) {
        return;
    }
    let binary = std::env::current_exe()
        .ok()
        .and_then(|path| Some(path.file_stem()?.to_string_lossy().into_owned()))
        .unwrap_or_default();
    // Without the hash cargo puts behind the name.
    let binary = binary.rsplit_once('-').map_or(&*binary, |(name, _)| name);
    let line = format!(
        "{SKIPPED} {binary}::{test}: {reason} ({} skipped in {binary} so far)\n",
        names.len()
    );
    // One write, so that lines of other threads do not end up inside it.
    // `eprint!` would be captured with the rest of the test's output.
    let _ = std::io::stderr().write_all(line.as_bytes());
}
