# DA3 Desktop

Reconstruct a coarse 3D scene from a recorded RGB video. The Mac sends the clip to a CUDA workstation, shows processing progress, and opens the gray voxel map and camera trajectory in Rerun. Saved recordings open offline.

The [desktop guide](apps/da3-desktop/README.md) covers setup, launch, the processing stages, job recovery, and the verified TUM demonstration.

- `apps/da3-desktop/` contains the Rust application and macOS packaging script.
- `scripts/` contains the Python pipeline that runs on the workstation.
- `tests/` contains Python unit tests and the shared viewer-format fixture.

Both machines use the same Git commit. The workstation runs the Python scripts directly from its checkout. CUDA packages, model weights, input videos, and run outputs are machine-local.
