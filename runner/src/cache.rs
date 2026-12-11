use anyhow::{Context, Result};
use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};
use uuid::Uuid;

// Codex: Use an OS lock so another process can recover after an interrupted run.
pub(super) fn lock(directory: &Path, name: &str) -> Result<File> {
    fs::create_dir_all(directory)?;
    let path = directory.join(name);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .with_context(|| format!("could not open cache lock {}", path.display()))?;
    file.lock()
        .with_context(|| format!("could not lock {}", path.display()))?;
    Ok(file)
}

// Codex: Preserve each run and replace the convenience copy only after a complete write.
pub(super) fn save_result(cache: &Path, encoded: &[u8]) -> Result<PathBuf> {
    let directory = cache.join("results");
    fs::create_dir_all(&directory)?;
    let result = directory.join(format!("{}.json", Uuid::new_v4()));
    write_private(&result, encoded)?;
    write_private(&cache.join("last-result.json"), encoded)
        .with_context(|| format!("result was saved at {}", result.display()))?;
    Ok(result)
}

// Codex: Create private files with restricted permissions before writing any data.
pub(super) fn write_private(path: &Path, contents: &[u8]) -> Result<()> {
    let temporary = path.with_file_name(format!(".{}.tmp", Uuid::new_v4()));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temporary)?;
    let written = file.write_all(contents).and_then(|()| file.sync_all());
    drop(file);
    let replaced = written.and_then(|()| fs::rename(&temporary, path));
    if replaced.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    replaced.with_context(|| format!("could not save {}", path.display()))
}

// Codex: Keep partially extracted binaries outside the live engine directory.
// The caller holds the engine's lock while constructing and using this directory.
pub(super) struct EngineStaging(PathBuf);

impl EngineStaging {
    pub(super) fn new(destination: &Path) -> Result<Self> {
        let staging = destination.with_extension("staging");
        if staging.exists() {
            fs::remove_dir_all(&staging)?;
        }
        fs::create_dir(&staging)?;
        Ok(Self(staging))
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }

    pub(super) fn publish(self, destination: &Path) -> Result<()> {
        fs::rename(&self.0, destination)
            .with_context(|| format!("could not publish engine to {}", destination.display()))
    }
}

impl Drop for EngineStaging {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Codex: Confirm that an unfinished extraction never creates a live engine directory.
    #[test]
    fn engine_becomes_visible_only_after_publish() -> Result<()> {
        let directory = std::env::temp_dir().join(format!("normiebench-{}", Uuid::new_v4()));
        fs::create_dir(&directory)?;
        let destination = directory.join("engine");
        let staging = EngineStaging::new(&destination)?;
        fs::write(staging.path().join("llama-bench"), b"test engine")?;
        assert!(!destination.exists());
        staging.publish(&destination)?;
        assert_eq!(fs::read(destination.join("llama-bench"))?, b"test engine");
        assert!(!destination.with_extension("staging").exists());
        fs::remove_dir_all(directory)?;
        Ok(())
    }

    // Codex: Verify two writers retain separate results and publish a complete convenience copy.
    #[test]
    fn concurrent_runs_keep_both_results() -> Result<()> {
        let directory = std::env::temp_dir().join(format!("normiebench-{}", Uuid::new_v4()));
        let (first, second) = std::thread::scope(|scope| {
            let first = scope.spawn(|| save_result(&directory, b"first"));
            let second = save_result(&directory, b"second");
            (first.join().unwrap(), second)
        });
        assert_eq!(fs::read(first?)?, b"first");
        assert_eq!(fs::read(second?)?, b"second");
        let last = fs::read(directory.join("last-result.json"))?;
        assert!(last == b"first" || last == b"second");
        fs::remove_dir_all(directory)?;
        Ok(())
    }
}
