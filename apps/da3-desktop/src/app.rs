use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::task::{Context, Poll, Waker};
use std::thread;
use std::time::Duration;

use eframe::egui;
use rfd::{AsyncFileDialog, FileHandle};

use crate::{Result, desktop_dir, job::Job, scene, viewer_executable};

enum Update {
    Progress(String),
    Finished(Result<PathBuf>),
}

enum Picker {
    Video,
    Recording,
}

type FileSelection = Pin<Box<dyn Future<Output = Option<FileHandle>> + Send>>;

struct Desktop {
    runs: PathBuf,
    source: Option<PathBuf>,
    run_id: Option<String>,
    updates: Option<Receiver<Update>>,
    recording: Option<PathBuf>,
    map_glb: Option<PathBuf>,
    status: String,
    error: Option<String>,
    dialog: Option<(Picker, FileSelection)>,
}

impl Desktop {
    fn new() -> Self {
        let mut app = Self {
            runs: desktop_dir().join("runs"),
            source: None,
            run_id: None,
            updates: None,
            recording: None,
            map_glb: None,
            status: "Select an RGB video to reconstruct.".into(),
            error: None,
            dialog: None,
        };
        match Job::latest(&app.runs) {
            Ok(Some(job)) => {
                app.source = Some(job.source.clone());
                app.start(job);
            }
            Ok(None) => {}
            Err(error) => app.error = Some(format!("Could not restore the last job. {error}")),
        }
        app
    }

    fn start(&mut self, job: Job) {
        self.run_id = Some(job.id.clone());
        self.recording = None;
        self.map_glb = None;
        self.status = "Checking job…".into();
        self.error = None;

        let (sender, receiver) = mpsc::channel();
        self.updates = Some(receiver);
        thread::spawn(move || {
            let result = job.run(|message| {
                let _ = sender.send(Update::Progress(message));
            });
            let _ = sender.send(Update::Finished(result));
        });
    }

    fn refresh(&mut self) {
        let Some(updates) = &self.updates else {
            return;
        };
        loop {
            match updates.try_recv() {
                Ok(Update::Progress(status)) => self.status = status,
                Ok(Update::Finished(result)) => {
                    self.updates = None;
                    match result {
                        Ok(result_path) => {
                            let folder = result_path.parent().unwrap_or(&result_path);
                            self.map_glb = Some(folder.join("map.glb")).filter(|p| p.is_file());
                            self.recording = Some(folder.join("scene.rrd")).filter(|p| p.is_file());
                        }
                        Err(error) => {
                            self.status = "Job needs attention.".into();
                            self.error = Some(error.to_string());
                        }
                    }
                    return;
                }
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => {
                    self.updates = None;
                    self.status = "Job monitor stopped.".into();
                    self.error = Some("Relaunch DA3 to check the saved job.".into());
                    return;
                }
            }
        }
    }

    fn open(&mut self, recording: &Path) {
        match scene::open(recording, &viewer_executable()) {
            Ok(()) => self.error = None,
            Err(error) => self.error = Some(error.to_string()),
        }
    }
}

impl eframe::App for Desktop {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.refresh();
        let active = self.updates.is_some();
        if let Some((_, selection)) = &mut self.dialog
            && let Poll::Ready(file) = selection
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
            && let Some((picker, _)) = self.dialog.take()
            && let Some(file) = file
        {
            match picker {
                Picker::Video => self.source = Some(file.path().to_owned()),
                Picker::Recording => self.open(file.path()),
            }
        }
        let choosing = self.dialog.is_some();
        if active || choosing {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::central_panel(&ctx.style()).inner_margin(24))
            .show(ctx, |ui| {
                ui.heading("DA3 Reconstruction");
                ui.add_space(20.0);
                ui.strong("RGB video");
                if let Some(source) = &self.source {
                    ui.add(egui::Label::new(source.display().to_string()).selectable(true));
                }
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(!active && !choosing, egui::Button::new("Choose video…"))
                        .clicked()
                    {
                        let dialog = AsyncFileDialog::new()
                            .set_parent(frame)
                            .set_title("Choose an RGB video")
                            .add_filter("Video", &["mp4", "mov", "m4v", "mkv", "avi", "webm"]);
                        let output = desktop_dir();
                        let folder = self
                            .source
                            .as_deref()
                            .and_then(Path::parent)
                            .unwrap_or(&output);
                        self.dialog = Some((
                            Picker::Video,
                            Box::pin(dialog.set_directory(folder).pick_file()),
                        ));
                    }
                    if ui
                        .add_enabled(
                            !active && !choosing && self.source.is_some(),
                            egui::Button::new("Start"),
                        )
                        .clicked()
                        && let Some(source) = &self.source
                    {
                        match Job::create(&self.runs, source.clone()) {
                            Ok(job) => self.start(job),
                            Err(error) => self.error = Some(error.to_string()),
                        }
                    }
                });
                ui.add_space(18.0);
                ui.separator();
                ui.add_space(12.0);
                ui.horizontal(|ui| {
                    if active {
                        ui.spinner();
                    }
                    ui.strong("Status");
                });
                ui.label(&self.status);
                if let Some(id) = &self.run_id {
                    ui.weak(format!("Job {id}"));
                }
                if let Some(glb) = &self.map_glb {
                    ui.add_space(6.0);
                    ui.strong("Standalone street map (map.glb)");
                    ui.add(egui::Label::new(glb.display().to_string()).selectable(true));
                }
                if let Some(error) = &self.error {
                    ui.colored_label(ui.visuals().error_fg_color, error);
                }
                ui.add_space(12.0);
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(self.recording.is_some(), egui::Button::new("Open result"))
                        .clicked()
                        && let Some(recording) = self.recording.clone()
                    {
                        self.open(&recording);
                    }
                    if ui
                        .add_enabled(!choosing, egui::Button::new("Open local recording…"))
                        .clicked()
                    {
                        let selection = AsyncFileDialog::new()
                            .set_parent(frame)
                            .set_title("Open a Rerun recording")
                            .set_directory(&self.runs)
                            .add_filter("Rerun recording", &["rrd"])
                            .pick_file();
                        self.dialog = Some((Picker::Recording, Box::pin(selection)));
                    }
                });
            });
    }
}

pub fn launch() -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([660.0, 400.0])
            .with_min_inner_size([540.0, 380.0]),
        ..Default::default()
    };
    eframe::run_native("DA3", options, Box::new(|_| Ok(Box::new(Desktop::new()))))
        .map_err(|error| format!("Cannot open the DA3 window: {error}").into())
}
