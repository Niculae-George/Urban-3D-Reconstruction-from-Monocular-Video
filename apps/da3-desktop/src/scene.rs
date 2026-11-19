use std::fs::{self, File};
use std::io::{BufReader, Write};
use std::path::Path;
use std::process::Command;

use rerun::components::FillMode;
use rerun::{Boxes3D, Color, LineStrips3D, Points3D, Radius, RecordingStreamBuilder, TextDocument};
use serde::Deserialize;

use crate::Result;

#[derive(Clone, Debug, Deserialize)]
pub struct Coverage {
    pub accepted_windows: usize,
    pub total_windows: usize,
    pub accepted_frames: usize,
    pub total_frames: usize,
    last_accepted_timestamp_seconds: Option<f64>,
    source_end_timestamp_seconds: Option<f64>,
}

impl Coverage {
    pub fn label(&self) -> String {
        let status = if self.accepted_windows < self.total_windows
            || self.accepted_frames < self.total_frames
        {
            "Partial"
        } else {
            "Full"
        };
        let mut label = format!(
            "{status} · {}/{} frames · {}/{} windows · Relative units",
            self.accepted_frames, self.total_frames, self.accepted_windows, self.total_windows
        );
        if let (Some(accepted), Some(end)) = (
            self.last_accepted_timestamp_seconds,
            self.source_end_timestamp_seconds,
        ) {
            label.push_str(&format!(
                " · Last accepted sample {accepted:.2} s / {end:.2} s"
            ));
        }
        label
    }
}

#[derive(Deserialize)]
struct Camera {
    center: [f64; 3],
}

#[derive(Deserialize)]
struct ViewerScene {
    version: u32,
    run_id: String,
    units: String,
    axes: String,
    origin: [f64; 3],
    cell_size: f64,
    cells: Vec<[i64; 3]>,
    trajectory: Vec<Camera>,
    coverage: Coverage,
}

impl ViewerScene {
    fn validate(&self) -> Result<()> {
        if self.version != 1 {
            return Err(format!(
                "Unsupported viewer JSON version {} (expected 1)",
                self.version
            )
            .into());
        }
        if self.units != "relative" || self.axes != "RDF" {
            return Err("Viewer JSON requires relative units and RDF axes".into());
        }
        if self.cells.is_empty() || self.trajectory.is_empty() {
            return Err("Viewer JSON requires voxel cells and camera centers".into());
        }
        let half_size = self.half_size();
        if !half_size.is_finite() || half_size <= 0.0 {
            return Err("Viewer JSON requires a finite positive voxel cell size".into());
        }
        if self.coverage.accepted_windows == 0
            || self.coverage.accepted_windows > self.coverage.total_windows
            || self.coverage.accepted_frames > self.coverage.total_frames
            || self.coverage.accepted_frames != self.trajectory.len()
        {
            return Err("Viewer JSON contains inconsistent frame or window coverage".into());
        }
        Ok(())
    }

    fn cell_center(&self, cell: [i64; 3]) -> [f32; 3] {
        std::array::from_fn(|axis| {
            (self.origin[axis] + (cell[axis] as f64 + 0.5) * self.cell_size) as f32
        })
    }

    fn half_size(&self) -> f32 {
        (self.cell_size / 2.0) as f32
    }
}

pub fn save(viewer_json: &Path, recording: &Path) -> Result<()> {
    let input = File::open(viewer_json)
        .map_err(|error| format!("Cannot open {}: {error}", viewer_json.display()))?;
    let scene: ViewerScene = serde_json::from_reader(BufReader::new(input))
        .map_err(|error| format!("Invalid viewer JSON in {}: {error}", viewer_json.display()))?;
    scene.validate()?;

    let centers: Vec<_> = scene
        .cells
        .iter()
        .map(|cell| scene.cell_center(*cell))
        .collect();
    let cameras: Vec<_> = scene
        .trajectory
        .iter()
        .map(|camera| camera.center.map(|value| value as f32))
        .collect();
    if centers
        .iter()
        .chain(&cameras)
        .flatten()
        .any(|value| !value.is_finite())
    {
        return Err("Viewer JSON coordinates exceed the Rerun numeric range".into());
    }

    let coverage = scene.coverage.label();
    let (stream, storage) = RecordingStreamBuilder::new("DA3")
        .recording_name(format!("{} · {coverage}", scene.run_id))
        .memory()?;
    stream.log_static("/", &rerun::ViewCoordinates::RDF())?;
    stream.log_static(
        "/Scene/Voxels",
        &Boxes3D::from_centers_and_half_sizes(centers, [[scene.half_size(); 3]])
            .with_colors([Color::from_rgb(164, 164, 164)])
            .with_fill_mode(FillMode::Solid),
    )?;
    let path_color = Color::from_rgb(255, 161, 44);
    if cameras.len() > 1 {
        stream.log_static(
            "/Scene/Camera path/Line",
            &LineStrips3D::new([cameras.iter().copied()])
                .with_colors([path_color])
                .with_radii([Radius::new_ui_points(1.5)]),
        )?;
    }
    stream.log_static(
        "/Scene/Camera path/Cameras",
        &Points3D::new(cameras)
            .with_colors([path_color])
            .with_radii([Radius::new_ui_points(3.0)]),
    )?;
    stream.log_static("/Coverage", &TextDocument::new(coverage))?;

    let folder = recording
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut temp = tempfile::NamedTempFile::new_in(folder)?;
    temp.write_all(&storage.drain_as_bytes()?)?;
    temp.as_file().sync_all()?;
    temp.persist_noclobber(recording)
        .map_err(|error| format!("Cannot save {}: {}", recording.display(), error.error))?;
    Ok(())
}

pub fn open(recording: &Path, rerun: &Path) -> Result<()> {
    let recording = fs::canonicalize(recording)
        .map_err(|error| format!("Cannot open recording {}: {error}", recording.display()))?;
    let mut child = Command::new(rerun)
        .args(["--port", "0", "--hide-welcome-screen"])
        .arg(&recording)
        .spawn()
        .map_err(|error| format!("Cannot launch Rerun at {}: {error}", rerun.display()))?;
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imports_version_one_fixture() -> Result<()> {
        let fixture = include_str!("../../../tests/fixtures/da3-viewer.json");
        let mut scene: ViewerScene = serde_json::from_str(fixture)?;
        scene.validate()?;
        assert_eq!(scene.cell_center(scene.cells[0]), [-0.125, 0.125, 1.125]);
        assert_eq!(scene.half_size(), 0.125);
        assert_eq!(scene.trajectory[1].center, [0.1, 0.0, 0.0]);
        assert_eq!(
            scene.coverage.label(),
            "Partial · 2/3 frames · 1/2 windows · Relative units"
        );
        scene.coverage.last_accepted_timestamp_seconds = Some(1.25);
        scene.coverage.source_end_timestamp_seconds = Some(2.5);
        assert!(
            scene
                .coverage
                .label()
                .ends_with("Last accepted sample 1.25 s / 2.50 s")
        );

        scene.version = 2;
        assert!(
            scene
                .validate()
                .unwrap_err()
                .to_string()
                .contains("Unsupported viewer JSON version 2")
        );
        Ok(())
    }
}
