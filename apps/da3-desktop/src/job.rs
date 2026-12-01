use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::{Result, scene};

const STATION: &str = "Licenta";
const POLL_INTERVAL: Duration = Duration::from_millis(1500);
const REMOTE_PREAMBLE: &str = r#"
set -eu
id=$1
owner=$2
project="$HOME/Licenta"
runs="$project/outputs/desktop/runs"
run="$runs/$id"
runtime="$project/scripts/run_da3_video.py"
owns_run() {
    if [ ! -f "$run/.desktop-owner" ] || [ "$(cat "$run/.desktop-owner")" != "$owner" ]; then
        echo "Station run $id belongs to another job." >&2
        exit 3
    fi
}
"#;

const PROBE: &str = r#"
check_runtime() {
    if [ ! -r "$runtime" ] || [ ! -x "$project/.venv-da3/bin/python" ] ||
       [ ! -x "$project/.venv-mesh/bin/python" ] ||
       [ ! -r "$project/scripts/export_da3_mesh.py" ] ||
       [ ! -r "$project/models/pretrained/depth-anything-3-small/model.safetensors" ] ||
       ! command -v tmux >/dev/null; then
        echo 'Station requires the DA3 desktop runtime, .venv-da3, .venv-mesh, DA3 Small weights and tmux.' >&2
        exit 4
    fi
}
if [ ! -d "$run" ]; then
    check_runtime
    mkdir -p -- "$runs"
    claim=$(mktemp -d "$runs/.$id.XXXXXX")
    trap 'rm -f -- "$claim/.desktop-owner"; rmdir -- "$claim/source" "$claim" 2>/dev/null || :' EXIT
    mkdir -- "$claim/source"
    printf '%s\n' "$owner" > "$claim/.desktop-owner"
    mv -T -n -- "$claim" "$run"
fi
owns_run
live=0
if tmux has-session -t "=$id" 2>/dev/null; then live=1; fi
# A worker writes its final status before its tmux session exits.
if [ -f "$run/status.json" ]; then
    age=$(($(date +%s) - $(stat -c %Y "$run/status.json")))
    printf 'status %s %s\n' "$live" "$age"
    cat -- "$run/status.json"
elif [ "$live" = 1 ]; then
    printf 'starting\n'
elif [ -d "$run/.launch" ]; then
    printf 'interrupted\n'
elif [ -f "$run/source/video" ]; then
    printf 'uploaded\n'
else
    check_runtime
    printf 'upload\n'
fi
"#;

const PUBLISH_UPLOAD: &str = r#"
owns_run
uploaded="$run/source/video.$3.upload"
[ "$(stat -c %s "$uploaded")" = "$4" ] || { echo 'Upload size did not match the source video.' >&2; exit 5; }
mv -T -n -- "$uploaded" "$run/source/video"
rm -f -- "$uploaded"
"#;

const LAUNCH: &str = r#"
owns_run
[ -f "$run/source/video" ]
if [ -f "$run/status.json" ] || tmux has-session -t "=$id" 2>/dev/null; then exit 0; fi
if ! mkdir -- "$run/.launch" 2>/dev/null; then
    [ -d "$run/.launch" ]
    exit
fi
tmux new-session -d -s "$id" -c "$project" /bin/sh -c '
    set -e
    exec >> "$1/run.log" 2>&1
    . .venv-da3/bin/activate
    exec python -u "$2" "$1" --run-id "$3"
' da3-worker "$run" "$runtime" "$id"
"#;

const LIST_REPORTS: &str = r#"
owns_run
for report in alignment.json fusion/summary.json mesh/mesh-report.json run.log; do
    if [ -f "$run/$report" ]; then printf '%s\n' "$report"; fi
done
"#;

#[derive(Clone, Debug)]
pub struct Job {
    pub id: String,
    pub source: PathBuf,
    pub folder: PathBuf,
    owner: String,
}

#[derive(Deserialize, Serialize)]
struct JobRecord {
    id: String,
    source: PathBuf,
    owner: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum State {
    Running,
    Complete,
    Partial,
    Failed,
}

#[derive(Deserialize)]
struct Status {
    run_id: String,
    state: State,
    stage: String,
    elapsed_seconds: f64,
    coverage: Option<scene::Coverage>,
    message: Option<String>,
}

#[derive(Debug)]
struct Disconnected(String);

impl std::fmt::Display for Disconnected {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for Disconnected {}

impl Job {
    pub fn create(runs_dir: &Path, source: PathBuf) -> Result<Self> {
        let source = source.canonicalize()?;
        if !source.is_file() {
            return Err("Select a video file.".into());
        }
        fs::create_dir_all(runs_dir)?;
        let created = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
        let owner = random_token()?;
        let temporary = tempfile::Builder::new()
            .prefix(&format!("da3-{created:013}-"))
            .tempdir_in(runs_dir.canonicalize()?)?;
        let id = temporary
            .path()
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or("Cannot generate a job ID.")?
            .to_owned();
        let metadata = JobRecord {
            id: id.clone(),
            source: source.clone(),
            owner: owner.clone(),
        };
        atomic_write(
            &temporary.path().join("job.json"),
            &serde_json::to_vec(&metadata)?,
        )?;
        Ok(Self {
            id,
            source,
            folder: temporary.keep(),
            owner,
        })
    }

    pub fn latest(runs_dir: &Path) -> Result<Option<Self>> {
        let entries = match runs_dir.read_dir() {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let mut folders = Vec::new();
        for entry in entries {
            let folder = entry?.path();
            if folder.join("job.json").is_file() {
                folders.push(folder);
            }
        }
        let Some(folder) = folders.into_iter().max() else {
            return Ok(None);
        };
        let folder = folder.canonicalize()?;
        let record: JobRecord = serde_json::from_reader(File::open(folder.join("job.json"))?)?;
        if folder.file_name().and_then(|name| name.to_str()) != Some(&record.id)
            || !record.id.starts_with("da3-")
            || !record
                .id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
            || record.owner.len() != 32
            || !record.owner.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(format!("Invalid job identity in {}", folder.display()).into());
        }
        Ok(Some(Self {
            id: record.id,
            source: record.source,
            folder,
            owner: record.owner,
        }))
    }

    pub fn run(&self, mut progress: impl FnMut(String)) -> Result<PathBuf> {
        let map_glb = self.folder.join("map.glb");
        let recording = self.folder.join("scene.rrd");
        if map_glb.is_file() || recording.is_file() {
            if !recording.is_file() && self.folder.join("viewer.json").is_file() {
                let _ = scene::save(&self.folder.join("viewer.json"), &recording);
            }
            let coverage = File::open(self.folder.join("status.json"))
                .ok()
                .and_then(|file| serde_json::from_reader::<_, Status>(file).ok())
                .filter(|status| status.run_id == self.id)
                .and_then(|status| status.coverage);
            progress(ready_label(coverage.as_ref()));
            return Ok(if recording.is_file() {
                recording
            } else {
                map_glb
            });
        }

        let mut missing_session = 0;
        loop {
            match self.advance(&recording, &mut progress, &mut missing_session) {
                Ok(true) => {
                    return Ok(if recording.is_file() {
                        recording
                    } else {
                        map_glb
                    });
                }
                Ok(false) => (),
                Err(error) if error.is::<Disconnected>() => {
                    missing_session = 0;
                    progress(format!(
                        "Disconnected from {STATION}. Reconnecting to {}…",
                        self.id
                    ));
                }
                Err(error) => return Err(error),
            }
            thread::sleep(POLL_INTERVAL);
        }
    }

    fn advance(
        &self,
        recording: &Path,
        progress: &mut impl FnMut(String),
        missing_session: &mut u8,
    ) -> Result<bool> {
        let probe = self.remote(PROBE, &[])?;
        let (header, body) = probe.split_once('\n').unwrap_or((&probe, ""));
        let fields: Vec<_> = header.split_whitespace().collect();
        match fields.as_slice() {
            ["upload"] => {
                *missing_session = 0;
                progress("Uploading original video…".into());
                self.upload()?;
            }
            ["uploaded"] => {
                *missing_session = 0;
                progress("Starting detached processing on Licenta…".into());
                self.remote(LAUNCH, &[])?;
            }
            ["starting"] => {
                *missing_session = 0;
                progress("Waiting for the station worker…".into());
            }
            ["status", live, age] => {
                let status: Status = serde_json::from_str(body)?;
                if status.run_id != self.id {
                    return Err("Station status belongs to a different job.".into());
                }
                if !matches!(status.state, State::Running) {
                    atomic_write(&self.folder.join("status.json"), body.as_bytes())?;
                    return self.finish(status, recording, progress);
                }
                if *live == "1" {
                    *missing_session = 0;
                    let elapsed = status.elapsed_seconds + age.parse::<f64>()?.max(0.0);
                    progress(format!(
                        "{} · {:.0}s elapsed",
                        stage_label(&status.stage),
                        elapsed
                    ));
                } else {
                    self.check_interruption(missing_session, progress, Some(body))?;
                }
            }
            ["interrupted"] => self.check_interruption(missing_session, progress, None)?,
            _ => return Err(format!("Unexpected station response: {header}").into()),
        }
        Ok(false)
    }

    fn check_interruption(
        &self,
        missing: &mut u8,
        progress: &mut impl FnMut(String),
        status: Option<&str>,
    ) -> Result<()> {
        *missing += 1;
        if *missing < 3 {
            progress("Checking whether the station worker is still running…".into());
            return Ok(());
        }
        if let Some(status) = status {
            atomic_write(&self.folder.join("status.json"), status.as_bytes())?;
        }
        self.download_failure_reports()?;
        Err(format!(
            "Job {} was interrupted: no tmux session or final status. Diagnostics: {}",
            self.id,
            self.folder.display()
        )
        .into())
    }

    fn finish(
        &self,
        status: Status,
        recording: &Path,
        progress: &mut impl FnMut(String),
    ) -> Result<bool> {
        if matches!(status.state, State::Failed) {
            self.download_failure_reports()?;
            let message = status
                .message
                .as_deref()
                .unwrap_or("Unknown processing error");
            return Err(format!(
                "{} failed. {message}. Diagnostics: {}",
                stage_label(&status.stage),
                self.folder.display()
            )
            .into());
        }

        let coverage = status
            .coverage
            .as_ref()
            .ok_or("Station result has no coverage report.")?;
        progress(format!("Downloading result · {}", coverage.label()));
        self.download("alignment.json", "alignment.json")?;
        self.download("fusion/summary.json", "summary.json")?;
        self.download("viewer.json", "viewer.json")?;
        self.download("mesh/map.glb", "map.glb")?;
        self.download("mesh/mesh-report.json", "mesh-report.json")?;
        if !recording.is_file() {
            progress("Saving local Rerun recording…".into());
            if let Err(error) = scene::save(&self.folder.join("viewer.json"), recording)
                && !recording.is_file()
                && !self.folder.join("map.glb").is_file()
            {
                return Err(error);
            }
        }
        progress(ready_label(Some(coverage)));
        Ok(true)
    }

    fn download_failure_reports(&self) -> Result<()> {
        let available = self.remote(LIST_REPORTS, &[])?;
        for (remote, local) in [
            ("alignment.json", "alignment.json"),
            ("fusion/summary.json", "summary.json"),
            ("mesh/mesh-report.json", "mesh-report.json"),
            ("run.log", "run.log"),
        ] {
            if available.lines().any(|name| name == remote) {
                self.download(remote, local)?;
            }
        }
        Ok(())
    }

    fn upload(&self) -> Result<()> {
        let nonce = random_token()?;
        let bytes = fs::metadata(&self.source)?.len().to_string();
        let item = format!("source/video.{nonce}.upload");
        let output = station_command("/usr/bin/scp")
            .arg(&self.source)
            .arg(self.scp_path(&item))
            .output()?;
        check_result(output, "Video upload", true)?;
        self.remote(PUBLISH_UPLOAD, &[&nonce, &bytes])?;
        Ok(())
    }

    fn download(&self, remote: &str, local: &str) -> Result<()> {
        let destination = self.folder.join(local);
        if destination.is_file() {
            return Ok(());
        }
        let temp = tempfile::NamedTempFile::new_in(&self.folder)?;
        let output = station_command("/usr/bin/scp")
            .arg(self.scp_path(remote))
            .arg(temp.path())
            .output()?;
        check_result(output, &format!("Download {remote}"), true)?;
        temp.as_file().sync_all()?;
        match temp.persist_noclobber(destination) {
            Ok(_) => Ok(()),
            Err(error) if error.error.kind() == io::ErrorKind::AlreadyExists => Ok(()),
            Err(error) => Err(error.error.into()),
        }
    }

    fn scp_path(&self, item: &str) -> String {
        format!("{STATION}:Licenta/outputs/desktop/runs/{}/{item}", self.id)
    }

    fn remote(&self, script: &str, args: &[&str]) -> Result<String> {
        let mut command = format!(
            "sh -c {} da3 {} {}",
            shell_arg(&format!("{REMOTE_PREAMBLE}\n{script}")),
            shell_arg(&self.id),
            shell_arg(&self.owner)
        );
        for arg in args {
            command.push(' ');
            command.push_str(&shell_arg(arg));
        }
        let output = station_command("/usr/bin/ssh")
            .arg("-T")
            .arg(STATION)
            .arg(command)
            .output()?;
        Ok(String::from_utf8(
            check_result(output, "Station request", false)?.stdout,
        )?)
    }
}

fn random_token() -> Result<String> {
    let mut bytes = [0; 16];
    File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    Ok(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

fn shell_arg(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\"'\"'"))
}

fn station_command(program: &str) -> Command {
    let mut command = Command::new(program);
    command.env("LC_ALL", "C").args([
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=5",
        "-o",
        "ServerAliveInterval=3",
        "-o",
        "ServerAliveCountMax=2",
    ]);
    command
}

fn check_result(output: Output, context: &str, scp: bool) -> Result<Output> {
    if output.status.success() {
        return Ok(output);
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let message = format!("{context} failed ({}). {}", output.status, stderr.trim());
    let transfer_disconnected = scp && {
        let diagnostic = stderr.to_ascii_lowercase();
        [
            "connection closed",
            "connection lost",
            "connection reset",
            "timed out",
            "broken pipe",
        ]
        .iter()
        .any(|phrase| diagnostic.contains(phrase))
    };
    if matches!(output.status.code(), None | Some(255)) || transfer_disconnected {
        return Err(Box::new(Disconnected(message)));
    }
    Err(message.into())
}

fn atomic_write(path: &Path, data: &[u8]) -> Result<()> {
    let mut temporary =
        tempfile::NamedTempFile::new_in(path.parent().ok_or("Missing output folder.")?)?;
    temporary.write_all(data)?;
    temporary.as_file().sync_all()?;
    temporary.persist(path).map_err(|error| error.error)?;
    Ok(())
}

fn stage_label(stage: &str) -> &str {
    match stage {
        "prepare" => "Sampling video frames",
        "reconstruct" => "Running DA3 inference",
        "mask" => "Segmenting dynamic objects",
        "align" => "Aligning overlapping windows",
        "classify_motion" => "Classifying moving vehicles",
        "fuse" => "Fusing the 3D scene",
        "export" => "Exporting occupied voxels",
        "mesh" => "Extracting 3D street mesh",
        other => other,
    }
}

fn ready_label(coverage: Option<&scene::Coverage>) -> String {
    coverage.map_or_else(
        || "Ready".into(),
        |coverage| format!("Ready · {}", coverage.label()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restores_original_job_after_source_is_disconnected() -> Result<()> {
        let temporary = tempfile::tempdir()?;
        let source = temporary.path().join("Test video.mp4");
        File::create(&source)?;
        let jobs = temporary.path().join("runs");
        let original = Job::create(&jobs, source.clone())?;
        fs::remove_file(source)?;

        let restored = Job::latest(&jobs)?.expect("saved job");
        assert_eq!(restored.id, original.id);
        assert_eq!(restored.source, original.source);
        assert_eq!(restored.folder, original.folder);
        assert_eq!(restored.owner, original.owner);
        Ok(())
    }

    #[test]
    fn exposes_saved_glb_and_regenerates_preview_offline() -> Result<()> {
        let temporary = tempfile::tempdir()?;
        let source = temporary.path().join("street.mp4");
        File::create(&source)?;
        let jobs = temporary.path().join("runs");
        let job = Job::create(&jobs, source)?;

        fs::write(
            job.folder.join("viewer.json"),
            include_str!("../../../tests/fixtures/da3-viewer.json"),
        )?;
        let status = serde_json::json!({
            "run_id": job.id,
            "state": "partial",
            "stage": "done",
            "elapsed_seconds": 12.5,
            "coverage": {
                "accepted_windows": 1,
                "total_windows": 2,
                "accepted_frames": 2,
                "total_frames": 3
            }
        });
        fs::write(job.folder.join("status.json"), serde_json::to_vec(&status)?)?;
        fs::write(job.folder.join("map.glb"), b"glTF")?;

        let mut progress = Vec::new();
        let output = job.run(|message| progress.push(message))?;
        assert!(job.folder.join("map.glb").is_file());
        assert!(job.folder.join("scene.rrd").is_file());
        assert_eq!(output, job.folder.join("scene.rrd"));
        assert!(progress.last().is_some_and(|label| label.contains("Partial")));
        Ok(())
    }
}
