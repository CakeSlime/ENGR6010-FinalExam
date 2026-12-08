# Autonomous Intelligent Inspection Using the Unitree Go2

An interactive Python presentation for Tyler O’Donnell’s ENGR 6010 AI in Robotics final exam at Middle Tennessee State University. Due December 8, 2026 at 5 PM CST. The 13-minute main talk uses frozen simulation results, measured physical evidence, animated explanations and keyboard-controlled comparisons. [Presenter guide](PRESENTER_GUIDE.md) · [Technical reference](TECHNICAL_REFERENCE.md) · [Printable keyboard sheet](KEYS.pdf)

## Install and launch

From the project root on Ubuntu with Python 3.12:

```bash
cd ~/Documents/ENGR6010/ENGR6010-Final-Exam
python3 -m venv .venv-presentation
.venv-presentation/bin/python -m pip install -r presentation/requirements.txt
.venv-presentation/bin/python presentation/main.py --fullscreen --offline
```

The presentation environment is independent of the existing JAX and PyTorch environments. After installation, the offline show reads files entirely from the project. `--offline` disables the optional model worker. The 1920 × 1080 virtual canvas scales proportionally and letterboxes on other resolutions. Windowed mode can be resized during a talk.

```bash
.venv-presentation/bin/python presentation/main.py --windowed --size 1366x768 --section q1 --offline
.venv-presentation/bin/python presentation/main.py --fullscreen --section q2 --offline
```

| Key | Action |
|---|---|
| Space / Right, Left | Move forward or back through scenes and intermediate builds |
| R, P | Restart the active animation or pause and resume it |
| F, H | Toggle fullscreen or open the keyboard overlay |
| 1–5 | Jump to application, Q1, Q2, physical evidence or conclusions |
| Q / Escape | Exit |
| Scene controls | Use the keys listed in the footer. L requests optional new local inference in the Q2 grounding scene. |

## Evidence modes

The presentation reads the submitted scan and replay arrays, manifests, checkpoints and camera media in `submission/`. Educational latent paths and small bin examples carry illustrative labels. Q1 forecast horizons use distinct recorded future arrays and the same persistence rule. The plot displays a single controlled scan window. Its adjacent table reports fresh-suite errors. Learned navigation replays retain their saved outcomes.

Scene 12 opens using previously measured CPU VLA outputs on the saved original and swapped simulator frames. Press C for the other canonical target, M for the other image and B for the other head. To measure a new policy call, launch without `--offline` and press L. The bounded CPU worker imports the existing `.venv-q2-gpu` environment, pinned CLIP sources and local weights. An explicit notice identifies loading or unavailable inference alongside the recorded result. Press O for recorded playback. Timing refers to the policy call and is labelled separately from model load. [Probe records](assets/q2_recorded_probe.json) · [VLA evaluation data](../submission/evidence/q2/)

Scene 15 opens with the verified stationary Go2 camera views and recorded offline proposals. A shows initial images, M compares the upright swap, N compares farther and near red scenes, S shows actual LiDAR points, D animates measured receipt timing, O displays odometry, and E shows external photographs. Public camera views keep real marker pixels and mask the background. All physical movement control stayed disabled. The link and sensor receipts left Q1 below its required 10 Hz. A local legacy capture can still be opened with `--physical-dir`.

[Physical evidence and methods](../submission/evidence/physical/README.md)

## Tests and image export

```bash
.venv-presentation/bin/python presentation/main.py --smoke-test
.venv-presentation/bin/python presentation/main.py --export training_runs/presentation_review --size 1366x768
.venv-presentation/bin/python presentation/main.py --export-figures training_runs/presentation_report_figures
```

Export supports `--size 1280x720`, `1366x768`, `1920x1080` and `1920x1200`. Add `--scene q1-forecast` for one scene and its keyboard variants. Native-resolution report figures include the original task diagram, DreamerV3 flow, symlog and two-hot example, imagination, measured forecasts, VLA architecture and matched outcomes. [Screenshot previews](screenshots/)

The application, diagrams and tests are original. A read-only review of the course reference presentations informed progressive reveal pacing, matched comparisons, export and layout checks. [Design attribution](TECHNICAL_REFERENCE.md#presentation-design-attribution) · [Frozen project evidence](../submission/README.md)
