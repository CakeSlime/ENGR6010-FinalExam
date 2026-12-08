# Stationary Unitree Go2 evidence

Collected by Tyler O’Donnell on December 7, 2026 for ENGR 6010 AI in Robotics at Middle Tennessee State University. The lab runs opened SDK2 image reads and DDS subscriptions for LiDAR and odometry. Motion control and the LiDAR power publisher stayed disabled.

| Evidence | Measurement |
| --- | --- |
| Original and swapped pair | 10 camera frames and three deskewed clouds in each. 443 and 440 odometry records respectively. Swapped LiDAR age at close was 1.125 s against 1.000 s. |
| Upright A/B and red C/D layouts | 19, 18, 19 and 18 frames. Both canonical instructions were evaluated offline on all 74 frames. |
| A/B steering | Left instruction gave more leftward yaw in 37/37 paired frames. Only 3/37 pairs produced opposite yaw signs. |
| Far and near red | Median forward proposals of 0.211 and 0.213 m/s. The near red prompt requested zero stops in 18 frames. Exact physical tape distances are unavailable. |
| Physical inference speed | About 0.50 s per warmed single-prompt CPU call. JPEG decoding and checkpoint load excluded. |
| LiDAR delivery | About 4 Hz raw with camera off, 1.9 Hz with camera on, and below 1 Hz deskewed. No usable 10 Hz sequence for Q1. |
| Ethernet | 10 Mb/s full-duplex negotiation, about 9.85 Mb/s received. Eleven unstable 100 Mb/s negotiations and four receive CRC errors. Network load plausibly contributed to sparse delivery. Internal publication rate and pre-delivery losses were unmeasured. |

## Data and figures

[Machine-readable results](results.json) include relative receipt and device times, counts, per-frame frozen proposals, derived metrics and separate experimental ablations. The recorded local run IDs are included for provenance. Raw camera, CDR, odometry, network logs, source timestamps and checksums are retained in the local archive. Public camera images retain only visually verified marker pixels in their recorded image coordinates. No input image was modified before the reported original frozen model calls. Cloud images plot only observed samples within 2 m of their reported frame origin. Odometry figures use offsets relative to the first sample. These publication transforms do not change the reported metrics.

- [Physical camera · initial pair](figures/camera_initial.png)
- [Physical camera · upright swap](figures/camera_swap.png)
- [Physical camera · farther versus near](figures/camera_distance.png)
- [LiDAR points](figures/lidar.png)
- [Reported stationary odometry](figures/odometry.png)
- [Delivered rates and device cadence](figures/cadence.png)
- [Frozen model selection and digests](../model_manifest.json)

The current optimizer, replay and selected model artifacts were preserved. Local results use capture IDs `go2_lab_20261207-163357`, `go2_controlled_20261207-164921` and `go2_ethernet_20261207-170603_3VI4vm`. In their respective directories, use `sha256sum -c --quiet LAB_SHA256SUMS` for both capture archives and `sha256sum -c --quiet SHA256SUMS` for Ethernet diagnostics. No live robot is needed to use the public evidence.

[External phone excerpts and provenance](external/README.md) show the stationary Go2 setup and original, swapped and single-red arrangements. Experimental measurements remain in the Go2 logs.

## Reproduce the offline views

From the repository root after installing the independent presentation environment:

```bash
.venv-presentation/bin/python presentation/main.py --offline --section physical
.venv-presentation/bin/python presentation/main.py --smoke-test
```

With the retained lab recordings and feature logs, `.venv-q1-gpu/bin/python build_physical_submission.py` regenerates the curated copy. The selected Q2 stop threshold is 0.98. For Q1 physical scoring, at least 23 consecutive measured 0.10 s observations are needed with 36 calibrated body-frame ray sectors, a surveyed goal, synchronized odometry and genuine accepted-action records. Available stationary evidence does not meet those conditions.
