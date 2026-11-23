# DA3 Desktop · coarse urban 3D mapping from RGB video

DA3 Desktop turns a recorded video from a single RGB camera into a standalone gray 3D street mesh (`map.glb`) and an interactive Rerun trajectory/coverage preview (`scene.rrd`). The user selects a clip on a Mac, a CUDA workstation reconstructs the scene, and the resulting `map.glb` and `scene.rrd` open offline on the Mac after the workstation disconnects.

The thesis prototype uses **pretrained Depth Anything 3 Small** to estimate the geometry of short overlapping frame windows. The project implements the end-to-end pipeline: timestamped sampling, sky and far-depth filtering, Sim(3) window alignment, TSDF surface extraction with bounded planar regularization, and desktop delivery. [DA3 paper](https://arxiv.org/abs/2511.10647) · [Upstream implementation](https://github.com/ByteDance-Seed/Depth-Anything-3)

## Thesis objective

Build a coarse 3D map of a local outdoor urban area from pedestrian-level RGB video. The map should preserve the relative layout of the ground, façades and large static obstacles along the camera path. The first deliverable is a standalone map of the observed street, saved as a gray triangle mesh in `map.glb`. After export, Rerun can preview that map with the estimated camera trajectory and coverage. The target map excludes people and sky. Background hidden by a person is recovered from other frames where available. A locally constrained patch that remains hidden can be completed generatively and identified separately in the GLB. Ambiguous gaps remain open.

1. **Establish an outdoor baseline.** Run the existing voxel pipeline on a short, continuous clip along a sidewalk or building frontage. Check that the ground, façade and a nearby obstacle have a coherent relative layout and that the camera path follows the recorded route.
2. **Extract a coarse mesh.** Use the accepted DA3 depth maps and aligned camera poses to fuse surfaces. Compare the mesh against the voxel map from the same clip. Check for doubled walls, false surfaces across openings and loss of large obstacles.
3. **Extend the mapped area.** Repeat the test on a second outdoor scene, then increase route length and include a turn. Record accepted coverage and inspect where alignment drift begins to distort the map.

The first milestone uses relative units and targets one short urban route. City-scale coverage, metric accuracy, textures, broader scene completion and real-time updates fall outside this milestone. The existing indoor TUM run remains a regression check for the working pipeline.

## System architecture

```mermaid
flowchart LR
    subgraph Mac["Mac · desktop client"]
        Video["Original RGB clip"]
        App["Rust app · choose video, monitor job, expose map.glb"]
        Writer["Rerun SDK · write scene.rrd"]
        Viewer["Offline GLB viewer & Rerun preview"]
        Video --> App
        Writer --> Viewer
    end

    subgraph Station["Linux workstation · CUDA"]
        Job["Detached tmux worker · Python"]
        Sample["FFmpeg · timestamped RGB frames"]
        DA3["DA3 Small · depth and cameras per window"]
        Geometry["Sky/far-depth mask · align windows · fuse"]
        Export["TSDF + planar mesh (map.glb) · viewer.json"]
        Job --> Sample --> DA3 --> Geometry --> Export
    end

    App -->|"SCP uploads original clip · SSH starts job"| Job
    Job -->|"SSH returns status for the same job ID"| App
    Export -->|"SCP downloads map.glb and viewer.json"| Writer
```

| Component | Technology and role |
| --- | --- |
| Desktop interface | Rust and eframe/egui display the job stage, elapsed time, coverage, and local `map.glb` path. The OS file picker selects the original clip or a saved recording. [Desktop controller](apps/da3-desktop/src/app.rs) |
| Job control | System SSH and SCP connect to the workstation. A detached tmux session runs the worker independently of the Mac's SSH connection. [Job controller](apps/da3-desktop/src/job.rs) |
| Geometry pipeline | Python orchestrates FFmpeg for sampling, PyTorch/CUDA for DA3 inference, NumPy for sky/far-depth filtering and Sim(3) alignment, and Open3D/trimesh for TSDF meshing and planar regularization. [Pipeline entry point](scripts/run_da3_video.py) · [Mesh exporter](scripts/export_da3_mesh.py) |
| Visualization | Standalone `map.glb` opens offline in any GLB viewer; the Rust Rerun SDK turns exported cells and camera centers into `scene.rrd`. [Recording writer](apps/da3-desktop/src/scene.rs) |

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

### 4. Fuse, extract the street mesh, and export

For pixel `(u, v)` with valid depth `d` (excluding top-connected sky and far-tail depths `> 2.5 * frame median`), back-projection along its camera ray gives `p_camera = d · K⁻¹ [u, v, 1]ᵀ`, where `K` is the intrinsic matrix. The pipeline uses the first accepted occurrence of each sampled image, places points and camera centers into the first window's frame, and runs two exports:

- **Standalone street mesh (`map.glb`):** integrates accepted depth maps into a sparse CPU TSDF volume (with voxel size scaled automatically from the run's median depth `D`), applies bounded local planar regularization to smooth corroborated wall and ground patches while keeping silhouettes and clearances open, and writes a neutral-gray glTF 2.0 binary. [Mesh exporter](scripts/export_da3_mesh.py)
- **Coarse voxel & trajectory preview (`viewer.json` → `scene.rrd`):** bins fused points into occupied cubes alongside the ordered camera centers and coverage metadata. [Point-cloud fusion](scripts/fuse_da3.py) · [Voxel export](scripts/export_da3_voxels.py) · [Viewer data example](tests/fixtures/da3-viewer.json)

## How the result reaches the interface

The Rust app polls the station using the saved job ID. The worker writes stage progress to `status.json` and diagnostics to `run.log`. If SSH drops after launch, tmux keeps the worker running, and the app resumes checking the same job upon reconnection.

When the job finishes (complete or partial), the Mac downloads `map.glb`, `viewer.json`, and summary reports, displays the local `map.glb` path, and writes `scene.rrd` locally. **Open result** launches Rerun with `scene.rrd`, while `map.glb` opens independently in any offline GLB viewer.

## Current results

The pipeline has been validated on two person-free outdoor urban segments from **Spiegelgasse** (Zürich) alongside the indoor **TUM RGB-D `freiburg1_xyz`** regression check, all using RGB-only input without metric depth or reference poses:

| Scene | Coverage | Output geometry | Offline & recovery |
| --- | --- | --- | --- |
| Outdoor · Spiegelgasse plaza-to-alley (`0–16.78 s`) | `11/14` windows (`68/84` frames, partial prefix) | `map.glb`: `27,255` triangles, `15,219` vertices (`6,970` voxels) | Reopened offline in Blender; `scene.rrd` validated |
| Outdoor · Spiegelgasse lower alley (`0–9.01 s`) | `6/6` windows (`37/37` frames, full) | `map.glb`: `11,648` triangles, `6,603` vertices (`auto-scale`) | End-to-end `da3-desktop` + SSH disconnect recovery |
| Indoor regression · TUM `freiburg1_xyz` (`6 s`) | `4/4` windows (`24/24` frames, full) | `100,953` occupied cells, `24` camera centers | Offline Rerun & GLB regression check |

### Outdoor visual results (person-free Spiegelgasse)

**1. Source landmarks & sky/far-depth filtering:** Top-connected sky and far-tail depth masking (`> 2.5 × median`) preserves sunlit foreground façades while extending accepted alignment past the bench and narrowing alley.

![Spiegelgasse person-free source landmarks](assets/readme/spiegelgasse-source-stills.jpg)

![Sky and far-depth mask diagnostics](assets/readme/spiegelgasse-sky-mask.png)

![Accepted 11-window coarse voxel map and camera trajectory](assets/readme/spiegelgasse-voxels-oblique.png)

**2. Standalone gray `map.glb` & bounded planar regularization:** Comparing the raw TSDF surface against bounded planar regularization shows flatter façades and street ground while keeping the alley passage open and unseen roofs/rears unfabricated.

![Raw TSDF vs planar-regularized mesh comparison](assets/readme/spiegelgasse-mesh-comparison.png)

| Pedestrian view | Elevated oblique view | Overhead plan view |
| :---: | :---: | :---: |
| ![Pedestrian view](assets/readme/spiegelgasse-mesh-pedestrian.png) | ![Oblique view](assets/readme/spiegelgasse-mesh-oblique.png) | ![Overhead view](assets/readme/spiegelgasse-mesh-overhead.png) |

**3. Replication on a second street segment (`da3-desktop`):** Running the frozen pipeline settings unchanged on the lower Spiegelgasse alley reproduces a clean, open street canyon end-to-end.

| Second segment · oblique view | Second segment · overhead view |
| :---: | :---: |
| ![Lower Spiegelgasse oblique](assets/readme/spiegelgasse-lower-oblique.png) | ![Lower Spiegelgasse overhead](assets/readme/spiegelgasse-lower-overhead.png) |

### Current status & next directions

- **Working today:** Person-free outdoor street segments in relative units, automatic desktop delivery of standalone `map.glb` and `scene.rrd`, and recovery across SSH disconnections. Low/narrow ground obstacles (such as a low bench or stone bollard) still blend coarsely at street-level voxel scales.
- **Next directions:** Testing on new outdoor locations/cameras, longer routes around street corners, and optional pedestrian masking/background completion (`O8`). Metric scale, textures, live streaming, and VR remain outside the current milestone.

## Run the application

From the repository root on the Mac:

```sh
sh apps/da3-desktop/package-mac.sh
open outputs/desktop/DA3.app
```

For prerequisites, station setup, recording paths and troubleshooting, see the [desktop operator guide](apps/da3-desktop/README.md).
