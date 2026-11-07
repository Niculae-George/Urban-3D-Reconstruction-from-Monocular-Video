# Monocular 3D reconstruction for VR

This project investigates how RGB video from a single camera can be used to reconstruct a three-dimensional environment for exploration in virtual reality. The initial focus is an offline reconstruction of a small, predominantly static indoor scene.

The resulting point cloud is estimated from images; it is not a LiDAR measurement. The project evaluates how accurately the estimated geometry represents the observed scene and where the reconstruction remains uncertain or incomplete.

## Approach

The proposed pipeline combines monocular depth estimation and visual camera pose estimation. Depth maps are projected into 3D using camera calibration, aligned across views and fused into a common representation. The resulting point cloud can be evaluated against reference data and prepared for VR exploration.

```text
RGB video + camera calibration
              ↓
  depth estimation + camera poses
              ↓
   scale alignment and 3D fusion
              ↓
   point cloud → VR exploration
```

Reference depth and camera poses are used for evaluation and diagnostics; they are not inputs to the intended RGB-only reconstruction. An urban extension is a possible future direction.

## Current state

The project includes pretrained single-image depth estimation, point-cloud projection from calibrated depth and initial depth evaluation against reference data. Data preparation for a depth fine-tuning experiment is in progress.

The depth baseline uses pretrained Depth Anything V2, including an indoor metric-depth model. Its predictions are compared with reference depth as an initial diagnostic. A fine-tuned variant is planned for comparison under the same evaluation protocol. These checks do not establish generalization or a complete 3D reconstruction. Camera pose estimation, multi-frame fusion, comprehensive evaluation and VR integration remain under development.

## Limitations

Monocular images do not by themselves guarantee metric scale or recovery of surfaces that the camera never observes. Errors in depth, camera motion and alignment can accumulate across frames. A plausible visualization alone does not establish geometric accuracy.

## Related work and proposed urban direction

Reconstructing an urban 3D environment from monocular video is an established research problem. The following work provides context for a possible urban extension of this project:

| Work | Approach and relevance |
| --- | --- |
| [Vid2Sim (Xie et al., CVPR 2025)](https://openaccess.thecvf.com/content/CVPR2025/html/Xie_Vid2Sim_Realistic_and_Interactive_Simulation_from_Video_for_Urban_Navigation_CVPR_2025_paper.html) | Reconstructs photorealistic, interactive urban simulation environments from monocular video using Gaussian Splatting and a mesh. Its overall video-to-simulation objective overlaps with the proposed direction. |
| [PlanarRecon (Xie et al., 2022)](https://arxiv.org/abs/2206.07710) | Reconstructs coherent, low-polygon 3D planes from monocular video with known camera poses. Its planar representation is relevant, although its reported evaluation focuses on indoor scenes. |
| [StreetSurf (2023)](https://arxiv.org/abs/2306.04988) | Reconstructs urban surfaces from posed images using an implicit neural representation and monocular geometric priors. It provides a dense reconstruction reference. |
| [The Earth Ain't Flat (Ansari et al., 2018)](https://robotics.iiit.ac.in/publications/2018/Ansari_The-Earth/) | Models roads using local planar patches with different orientations for monocular vehicle reconstruction. Sloped-road modeling itself is therefore not a new contribution. |
| [PanoRecon (Wu et al., CVPR 2024)](https://openaccess.thecvf.com/content/CVPR2024/papers/Wu_PanoRecon_Real-Time_Panoptic_3D_Reconstruction_from_Monocular_Video_CVPR_2024_paper.pdf) | Fuses geometry and panoptic semantics from monocular video with known poses, evaluated on indoor scenes. It is relevant to semantic multi-frame reconstruction. |
| [3D reconstruction of street view scenarios using a single monocular camera (TUM thesis)](https://mediatum.ub.tum.de/doc/1747378/luq3htv4i2m33swxerfkj33ty.pdf) | Combines street-level video, camera calibration and pose estimation, SegFormer segmentation, and neural 3D reconstruction. Its pipeline warrants a detailed comparison. |

A possible distinguishing direction is an **offline, compact semantic urban mesh** built from RGB video: fuse multiple views into road and facade surfaces, preserve local road slopes, and distinguish observed geometry from inferred completion and unknown areas. Evaluate geometry accuracy, coverage, mesh complexity, and the effect of multi-frame fusion and local road slopes against simpler baselines. This is a proposed direction, not an implemented capability or a demonstrated research novelty; further literature review and experiments are needed. Camera calibration alone does not resolve monocular metric scale ambiguity.

Related monocular perception and 2D-to-3D work also informs the project’s design. [TRISTAR](https://drive.google.com/file/d/1MXxOTgggA8TboaoaHpeuxqS4MqlcM-cX/view) combines monocular depth with image-structure cues for indoor navigation, while [2D to 3D Vehicle Damage Segmentation in Gaussian Splatting](https://drive.google.com/file/d/1oZte9ImWg0Xv0ceRNVd70bny6MxjSy8U/view) studies transferring image masks into a multi-view 3D representation. These works motivate testing complementary cues, camera alignment, visibility handling and cross-view consistency. Their tasks and representations differ from this project; neither demonstrates this project’s reconstruction or VR goals.
