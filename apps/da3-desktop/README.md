# DA3 Desktop

DA3 turns a recorded RGB clip into a coarse 3D map and an estimated camera path. The Mac controls the job and opens the result in Rerun. The CUDA workstation performs the reconstruction. The saved recording opens on the Mac with the station unavailable.

## Run on the Mac

From the repository root:

```sh
sh apps/da3-desktop/package-mac.sh
open outputs/desktop/DA3.app
```

Skip the build when the bundle already exists. The packaging script keeps the Rust build cache in `outputs/desktop/target/` and signs the bundle ad hoc for local use. Install the executable [Rerun CLI 0.24.1 for Apple Silicon](https://github.com/rerun-io/rerun/releases/download/0.24.1/rerun-cli-0.24.1-aarch64-apple-darwin) as `outputs/desktop/tools/rerun-0.24.1` and set its executable bit. The bundle resolves `outputs/desktop/` relative to the checkout used at build time. Rebuild after moving the checkout.

1. Choose an RGB clip and press **Start**. Use a 30–60 fps clip with roughly three seconds or more so sampling yields the required nine frames.
2. Watch the stage, elapsed time and job ID in DA3. Restore station access if the connection drops. DA3 resumes polling the same ID.
3. Click **Open result** when ready. Drag in Rerun to orbit and scroll to zoom. Use **Open local recording…** to open an earlier `.rrd`.

Processing requires the SSH alias `Licenta` to work in batch mode. The launcher expects `~/Licenta/.venv-da3`, DA3 Small weights in `~/Licenta/models/pretrained/depth-anything-3-small/`, and `tmux`. The station needs FFmpeg available on its path or through `imageio_ffmpeg` in that environment. Keep the Mac and station on the same Git commit. The worker starts from `~/Licenta` and runs [scripts/run_da3_video.py](../../scripts/run_da3_video.py) from the checkout. Activate `.venv-da3` on the station and run `python -m unittest discover -s tests` to check the pipeline without running inference.

## From video to the interface

```mermaid
sequenceDiagram
    actor User
    participant DA3 as DA3 on Mac
    participant Station as SSH and tmux on Licenta
    participant Viewer as Rerun on Mac

    User->>DA3: Choose video and press Start
    DA3->>DA3: Save local job.json
    DA3->>Station: Upload original video to a temporary path
    DA3->>Station: Check byte count, publish source/video, start tmux
    Note over Station: The detached worker samples, reconstructs, aligns, fuses and exports
    loop Until terminal status
        DA3->>Station: Poll by job ID
        Station-->>DA3: Current stage and elapsed time
    end
    alt Complete or partial
        Station-->>DA3: Terminal status and compact exports
        DA3->>DA3: Save scene.rrd
        User->>DA3: Open result
        DA3->>Viewer: Open the local scene.rrd
    else Failed
        Station-->>DA3: Failed stage and available diagnostics
    end
```

[app.rs](src/app.rs) implements the native file pickers and status controls. [job.rs](src/job.rs) uses system SSH and SCP in a background worker. **Start** assigns a run ID and writes `job.json` before contacting the station. The Mac original stays at the selected path. The station publishes a byte-for-byte copy as `source/video` only after the upload and size check succeed. The ownership marker and launch lock protect the run directory from another job and guard against starting the same run twice.

## What the station does with the clip

`run_da3_video.py` starts each stage in order and publishes progress for the Mac.

```mermaid
flowchart TD
    Input["source/video · original bytes kept on disk"]
    Sample["prepare_da3_video.py · sample by presentation timestamp"]
    Frames["frames/ · frames.json · images.json"]
    Infer["reconstruct_da3.py · DA3 Small on CUDA"]
    Windows["input/ · window depth, confidence, intrinsics and poses"]
    Align["align_da3.py · fit and check consecutive overlaps"]
    Decision{"Alignment outcome"}
    Fuse["fuse_da3.py · back-project the accepted prefix"]
    Cloud["fusion/ · relative point cloud and camera centers"]
    Export["export_da3_voxels.py · deduplicate occupied cells"]
    Result["viewer.json · voxel cells, trajectory and coverage"]
    Failed["Failed status · stage diagnostics"]

    Input --> Sample --> Frames --> Infer --> Windows --> Align --> Decision
    Decision -->|All accepted| Fuse
    Decision -->|Residual threshold exceeded after a valid prefix| Fuse
    Decision -->|Invalid or unexpected failure| Failed
    Fuse --> Cloud --> Export --> Result
```

1. **Sample.** FFmpeg decodes the first video stream, normalizes presentation timestamps to the first frame, and saves the first available RGB frame in each 250 ms bucket. It skips empty buckets, so the rate is about 4 fps even for variable-rate inputs. `frames.json` keeps the zero-based decoded source index and actual timestamp of each selected PNG.
2. **Infer.** DA3 Small reads ordered samples in sequential windows of eight frames with stride six, processing resolution 350, and the `saddle_balanced` reference strategy. The final full window shifts back to cover the tail when needed. For 24 samples, the zero-based window ranges are 0–7, 6–13, 12–19 and 16–23. DA3 saves depth, intrinsics, camera poses and confidence for each window. These predictions use RGB only.
3. **Align.** For each pair of consecutive windows, estimate a 3D similarity transform (rotation, translation and uniform scale) from points with matching pixels in their first shared image. Check the residuals across all shared images, including the held-out overlap. Desktop thresholds are a normalized median of 0.15 and p90 of 0.40. Accepted transforms compose into the first window's coordinate frame. A residual-threshold rejection stops propagation: the checked prefix can produce a **Partial** result and later windows stay out of the map. Unexpected stage errors produce **Failed** status.
4. **Fuse and export.** Back-project accepted depth pixels, transform the points and camera centers into the common frame, and use the first accepted occurrence of each source frame. The full cloud and per-frame arrays stay on the station. The exporter groups finite points into unique grid cells using `floor((point - origin) / cell_size)`, with a zero origin and an edge length of **0.04 relative units**. `viewer.json` v1 carries the signed cell indices, ordered camera centers, source indices, timestamps and coverage. The [sample payload](../../tests/fixtures/da3-viewer.json) documents the fields.

## Reconnection and saved output

```mermaid
flowchart LR
    Start["Start or relaunch DA3"]
    Saved{"Local scene.rrd exists?"}
    Poll["Check the saved job ID on Licenta"]
    Transfer["Fetch compact exports and save scene.rrd"]
    Ready["Ready · open the local file in Rerun"]
    Retry["Disconnected · retry the same ID"]
    Error["Report failure or interrupted worker"]

    Start --> Saved
    Saved -->|Yes| Ready
    Saved -->|No| Poll
    Poll -->|Running| Poll
    Poll -->|SSH lost| Retry --> Poll
    Poll -->|Complete or partial| Transfer --> Ready
    Transfer -->|SSH lost| Retry
    Poll -->|Failed or worker missing without final status| Error
```

The station worker runs inside detached `tmux`, appends to `run.log`, and atomically updates `status.json` at stage boundaries. DA3 polls about every 1.5 seconds between requests. After a restart it restores the most recent saved job. An interrupted upload can retry if the Mac original is still available. Once the upload is published, the station copy is sufficient. If there is no terminal status and the worker is missing across successive checks, DA3 reports an interruption.

On success or partial success, the Mac saves terminal `status.json` and downloads `viewer.json`, `alignment.json` and `fusion/summary.json` (locally `summary.json`). It also attempts to fetch available diagnostics, including `run.log`, on failure or interruption.

| Location | Contents |
| --- | --- |
| Mac source path | Original video selected by the user. |
| Station `~/Licenta/outputs/desktop/runs/<id>/` | Uploaded original, sampled PNGs and manifests, settings, raw predictions, alignment, fused cloud, coverage and log. |
| Mac `outputs/desktop/runs/<id>/` | Job identity, reports, compact viewer data and `scene.rrd`. |

[scene.rs](src/scene.rs) reads the viewer data and converts cell indices to cube centers using `origin + (index + 0.5) * cell_size`. It records static gray boxes, an amber path through the estimated camera centers, and a coverage panel in Rerun. Both geometry and trajectory use relative scale and RDF axes (right, down, forward). The interface receives a 3D result and status. The original RGB stream remains a separate file for later access, with no synchronized video playback in the current app.

**Coverage** counts accepted versus sampled frames and accepted versus reconstructed windows. The timestamp pair is the last accepted sample and the last decoded source timestamp, measured from the first presented frame. Even full coverage describes sampled frames and windows. Empty cells can come from occlusion, missing predictions or filtering. A coarse map can show relative layout while retaining holes and locally distorted surfaces.

## Verified run

The six-second TUM fr1/xyz RGB demo, `da3-1795104826739-y4IXh7`, retained 24/24 samples across 4/4 windows. It produced 100,953 cells and 24 estimated camera centers in 18.44 s on the station. The last sample was at 5.75 s and the last decoded source timestamp at 5.98 s. The same `tmux` job survived an intentional SSH interruption. The map was inspected from several views and the recording was reopened with station SSH blocked. The local recording is `outputs/desktop/runs/da3-1795104826739-y4IXh7/scene.rrd`.
