# ENGR 6010 training instructions

Run these commands in Ubuntu on the laptop. The two GPU environments and CLIP weights are already installed. See `GPU_SETUP_STATUS.md` if the workspace is moved.

```bash
cd ~/Documents/ENGR6010/ENGR6010-Final-Exam
mkdir -p training_runs
run="training_runs/$(date +%Y%m%d-%H%M%S)"
nohup bash -c '
  ./collect_training.sh "$1" &&
  ./train_sequential.sh "$1" &&
  ./evaluate_training.sh "$1"
' bash "$run" > "$run.job.log" 2>&1 < /dev/null &
printf 'PID %s\nRun %s\nLog %s\n' "$!" "$run" "$run.job.log"
```

This runs independently of Codex and the terminal. Keep the laptop powered and awake. Each stage acquires the same GPU lock and the training script finishes Dreamer before starting VLA.

## What runs and where it saves

| Stage | Configuration and expected outputs |
|---|---|
| Collect | Copies the 24 original demonstrations into the new run and attempts 48 additional expert demonstrations on layouts 300–323. Recovery starts randomize the simulator's forward position, lateral position and yaw. Check `collection.jsonl` for arrivals, timeouts and final error. All attempts remain in the run's `recordings/` folder. |
| DreamerV3 | Trains size1m from initialization for 6,000 simulator transitions with seed 6010, one environment, sequence batch 2 × 16, train ratio 8 and float32. The `go2_diverse` task samples recovery starts on 65% of resets. It also varies layout and target as before. Outputs include `q1/config.yaml`, `q1/ckpt/latest`, `q1/replay/` and JSONL metrics. Checkpoints save approximately every five seconds. Evaluation uses the latest completed checkpoint. |
| Spatial VLA | Trains the existing head for up to 100 epochs with frozen CLIP. It uses successful demonstrations, samples every third frame and retains every frame in the last 12 transitions to emphasize approach and stopping. The same layout-based split keeps paired targets together. Outputs include `q2/head.pt`, the best offline validation checkpoint, and `q2/metrics.json`. Both training stages write to `training.log`. |
| Evaluate | Compares the scripted expert and both new policies under identical conditions. Each policy runs four nominal trials on layouts 110–111 and four recovery trials on layouts 210–211. Each trial allows 200 transitions. A fresh `evaluation.*` directory contains six result tables, GIFs and a log. Count `arrival` as success and compare final error, reasons and steps. Use the nominal suite for comparison with the original saved trials. |

### Timing on this laptop

| Stage | Measured script smoke | Estimated full run |
|---|---:|---:|
| Collection | 4.5 seconds for two recovery demos, both arrivals | 1–3 minutes |
| Dreamer training | 13.9 seconds for 80 steps, 24 finite loss entries | 3–5 minutes at about 30–33 warmed decisions/s |
| VLA training | 5.1 seconds for two epochs and sparse smoke sampling | 1–2 minutes, primarily CLIP feature extraction |
| Evaluation | 35.2 seconds for 12 capped trials | 2–5 minutes depending on episode length and GIF writing |

Full-run durations are estimates extrapolated from bounded checks. Smoke trials capped at four steps record `evaluation_budget` and serve as execution checks.

### Monitor or rerun a stage

```bash
tail -f "$run.job.log"
# In another terminal, after setting run to the path printed at launch:
tail -f "$run/training.log"
nvidia-smi -l 2
```

Press Ctrl+C to leave a monitor. It does not stop the background job. To summarize a finished evaluation:

```bash
python3 - "$run" <<'PY'
import json, sys
from collections import Counter
from pathlib import Path

for path in sorted(Path(sys.argv[1]).glob("evaluation.*/*/results.json")):
    trials = json.loads(path.read_text())
    counts = Counter(trial["reason"] for trial in trials)
    print(path.parent.parent.name, path.parent.name, f'{counts["arrival"]}/{len(trials)}', dict(counts))
PY
```

- If the GPU lock is busy, check `nvidia-smi` and the job log before starting another run. If CUDA is unavailable, run `nvidia-smi` directly from the Ubuntu terminal and consult `GPU_SETUP_STATUS.md`.
- If collection fails, check `collect.stderr.log` and the job log. Launch a fresh run directory after correcting the issue. Training also requires a fresh output directory once either model has started. Interrupted runs retain their saved checkpoints and logs.
- If evaluation alone fails, fix the logged error and run `./evaluate_training.sh "$run"`. It writes to a fresh directory and uses existing checkpoints. If VLA has too few recovery examples, inspect the arrival reasons in `collection.jsonl` before interpreting its score.
- To repeat the short check, choose a fresh path and pass `--smoke` to all three scripts. The verified run is under `training_runs/script_smoke`.

## Connect the GitHub remote

The workspace has no local Git repository. A read-only lookup of the GitHub URL succeeded and returned no branch refs. The steps below initialize local metadata and attach the remote whenever you choose to do so.

```bash
cd ~/Documents/ENGR6010/ENGR6010-Final-Exam
git init -b main
git remote add origin https://github.com/CakeSlime/ENGR6010-FinalExam.git
git remote -v
git ls-remote --symref origin HEAD 'refs/heads/*'
git status --short --untracked-files=all
git add --dry-run .
```

If the remote has acquired any branches, inspect their history before staging. Set a repository-specific Git author name and email if Git reports that identity is missing.

The ignore rules exclude the three nested source repositories in `.external/`, local environments, GPU verification output, new training runs and local credential paths. The largest candidate file was about 8 MB, an existing Dreamer agent checkpoint. A targeted scan found no common plaintext key or token patterns in candidate text. The course reports include author-identifying information and should be reviewed for intended visibility before staging. Nothing was staged or pushed.
