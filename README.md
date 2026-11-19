# DA3 Desktop · 3D reconstruction from RGB video

DA3 Desktop turns a recorded video from a single RGB camera into an interactive 3D map and an estimated camera trajectory. The user selects a clip on a Mac, a CUDA workstation reconstructs the scene, and Rerun displays the result as gray voxels with an amber camera path. The resulting `scene.rrd` opens locally after the workstation disconnects.

The thesis prototype uses **pretrained Depth Anything 3 Small** to estimate the geometry of short groups of frames. The project implements the rest of the pipeline: sampling a video, joining the groups in one coordinate system, fusing their geometry, and delivering an inspectable recording to the desktop. [DA3 paper](https://arxiv.org/abs/2511.10647) · [Upstream implementation](https://github.com/ByteDance-Seed/Depth-Anything-3)

## System architecture

```mermaid
flowchart LR
    subgraph Mac["Mac · desktop client"]
        Video["Original RGB clip"]
        App["Rust app · choose video and monitor job"]
        Writer["Rerun SDK · write scene.rrd"]
        Viewer["Rerun viewer · orbit, zoom, reopen offline"]
        Video --> App
        Writer --> Viewer
    end

    subgraph Station["Linux workstation · CUDA"]
        Job["Detached tmux worker · Python"]
        Sample["FFmpeg · timestamped RGB frames"]
        DA3["DA3 Small · depth and cameras per window"]
        Geometry["Align windows · fuse points · voxelize"]
        Export["viewer.json · cells, path and coverage"]
        Job --> Sample --> DA3 --> Geometry --> Export
    end

    App -->|"SCP uploads original clip · SSH starts job"| Job
    Job -->|"SSH returns status for the same job ID"| App
    Export -->|"SCP downloads compact result"| Writer
```

| Component | Technology and role |
| --- | --- |
| Desktop interface | Rust and eframe/egui display the job stage, elapsed time and coverage. The OS file picker selects the original clip or a saved recording. [Desktop controller](apps/da3-desktop/src/app.rs) |
| Job control | System SSH and SCP connect to the workstation. A detached tmux session runs the worker independently of the Mac's SSH connection. [Job controller](apps/da3-desktop/src/job.rs) |
| Geometry pipeline | Python orchestrates FFmpeg for sampling, PyTorch/CUDA for DA3 inference, NumPy for geometry and alignment, and trimesh for point-cloud exports. [Pipeline entry point](scripts/run_da3_video.py) |
| Visualization | The Rust Rerun SDK turns the exported cells and camera centers into a recording. Rerun 0.24.1 opens the saved file on the Mac. [Recording writer](apps/da3-desktop/src/scene.rs) |

Both machines use the same Git revision. The workstation runs Python directly from its checkout. The CUDA environment, model weights, source clips and generated recordings live on the machines that use them.

## From a video to a common 3D map

```mermaid
flowchart TD
    Clip["RGB video · original bytes preserved"]
    Sample["Sample roughly 4 frames/s from video timestamps"]
    Predict["Predict depth, camera poses, intrinsics and confidence per window"]
    Align["Fit rotation, translation and scale on the first shared frame"]
    Check{"Does the alignment pass on all shared frames?"}
    Continue["Accept window and compose its transform into the first window"]
    Stop["Stop at the accepted prefix"]
    Failed["Report a failed job and keep diagnostics"]
    Fuse["Back-project accepted frames and combine their points"]
    Voxel["Group points into gray occupied cells"]
    Clip --> Sample --> Predict --> Align --> Check
    Check -->|Yes| Continue
    Continue -->|Another window remains| Align
    Continue -->|Last window| Fuse
    Check -->|Residual check fails| Stop --> Fuse
    Align -->|Invalid input or processing error| Failed
    Fuse --> Voxel
```

### 1. Send and sample the video

When the user presses **Start**, the Mac saves a job ID locally and uploads the original bytes to a temporary path over SCP. The station checks the byte count, publishes the upload as `source/video` and starts the worker. The source remains available at the chosen path on the Mac and in the station job directory.

FFmpeg decodes the first video stream. The sampler uses presentation timestamps relative to the first frame and keeps the first available RGB image in each 250 ms bucket. This gives about four samples per second for ordinary 30–60 fps clips, including variable-frame-rate input. The manifest records each sample's source frame index and actual timestamp. [Video sampler](scripts/prepare_da3_video.py)

### 2. Estimate depth and cameras in overlapping windows

DA3 Small receives only the sampled RGB images. Each prediction includes depth per pixel, confidence, camera intrinsics and world-to-camera poses. Intrinsics describe how camera-space points project onto the image. Poses describe the position and orientation of the camera relative to the window. The pretrained model runs on the workstation's GPU.

The desktop pipeline uses eight-frame windows and advances by six, so consecutive windows share at least two images. A final full window can shift back to cover the end of the clip. On the 24-sample demo the windows are `0–7`, `6–13`, `12–19` and `16–23`. Windowing bounds the number of images in a single GPU inference and gives the next stage shared observations for alignment. [DA3 runner](scripts/reconstruct_da3.py)

### 3. Join the windows in a common coordinate system

Each inference window has its own spatial reference. The pipeline back-projects the first shared image in both windows and pairs 3D points predicted at the same pixel. From these pairs it robustly fits a similarity transform `p_aligned = s R p + t`, with uniform scale `s`, rotation `R` and translation `t`. Confidence weights and robust reweighting limit the influence of unreliable points.

The fitted transform is checked on every shared image, including the images held out of the fit. The desktop pipeline requires normalized residuals with median at most 0.15 and 90th percentile at most 0.40 on each shared image. Successful transforms compose into the first window's frame. If an overlap exceeds the thresholds, the pipeline can return the connected prefix as a **Partial** result. Missing or invalid geometry and other processing errors can fail the job. [Window alignment](scripts/align_da3.py)

### 4. Fuse the points and build the voxel map

For pixel `(u, v)` with predicted depth `d`, back-projection along its camera ray gives `p_camera = d · K⁻¹ [u, v, 1]ᵀ`, where `K` is the intrinsic matrix. The pipeline uses the estimated camera pose and the accepted window transform to place that point in the common frame. It uses the first accepted occurrence of each sampled image, so overlapping windows do not contribute the same image twice. The same transforms place the estimated camera centers in the map.

The exporter bins fused points into a regular grid with a cell edge of **0.04 relative units**. Each occupied cell becomes one gray cube. The compact `viewer.json` contains cell indices, the ordered camera centers, the grid definition and coverage. The full point cloud, frame predictions and alignment diagnostics remain available on the station. [Point-cloud fusion](scripts/fuse_da3.py) · [Voxel export](scripts/export_da3_voxels.py) · [Viewer data example](tests/fixtures/da3-viewer.json)

## How the result reaches the interface

The Rust app polls the station using the saved job ID. The worker writes stage progress to `status.json` and diagnostics to `run.log`. If SSH drops after launch, tmux keeps the worker running. When the connection returns, the app resumes checking the same job. A finished job reports how many sampled frames and windows contributed to the map. A partial result also shows how far the accepted sequence extends.

The Mac downloads `viewer.json` and the summary reports, then writes `scene.rrd` locally. **Open result** launches Rerun with that file. The viewer shows gray voxel cells, an amber line through the estimated camera centers, and coverage statistics. It supports orbit and zoom. **Open local recording…** reopens an earlier result with the workstation disconnected. The RGB video remains a separate file.

## Demonstration and interpretation

The desktop workflow was demonstrated on a six-second RGB clip from TUM RGB-D `freiburg1_xyz`. Reference depth and reference poses were excluded from reconstruction. [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)

| Measured on the demonstration | Result |
| --- | --- |
| Accepted samples and windows | 24/24 frames and 4/4 windows |
| Output geometry | 100,953 occupied cells and 24 estimated camera centers |
| Station processing time | 18.44 seconds on a GTX 1080 Ti |
| Recovery | Same job recovered after intentional SSH interruption |
| Offline use | Saved scene reopened on the Mac with station SSH blocked |

The demonstration shows a coarse desk and nearby objects, with holes and some local surface distortion. Distances and cell size are in relative units because the RGB-only pipeline has no metric calibration. An empty cell can represent missing evidence or occlusion. Full coverage means that all sampled frames contributed, and does not measure geometric accuracy or how much of the physical scene has been seen. The prototype processes recorded clips in batch.

## Run the application

From the repository root on the Mac:

```sh
sh apps/da3-desktop/package-mac.sh
open outputs/desktop/DA3.app
```

For prerequisites, station setup, recording paths and troubleshooting, see the [desktop operator guide](apps/da3-desktop/README.md).
