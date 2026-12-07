"""Behavior cloning on paired simulated trials with frozen CLIP spatial features."""

import argparse
import json
import math
import time
from pathlib import Path
import clip
from markers import marker_geometry
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


def crops(frame):
    image = Image.fromarray(frame)
    width, height = image.size
    return [
        image.crop((left, 0, left + width // 2, height))
        for left in (0, width // 4, width // 2)
    ]


class ActionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Linear(512, 32)
        self.text = nn.Linear(512, 32)
        self.action = nn.Sequential(
            nn.Linear(96 + 5, 96),
            nn.ReLU(),
            nn.Linear(96, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
        )

    def forward(self, vision, text, geometry, language_weights):
        fused = self.visual(vision) * self.text(text).unsqueeze(1)
        selected = (geometry * language_weights[:, :, None]).sum(1)
        out = self.action(torch.cat((fused.flatten(1), selected * 5), dim=1))
        return torch.stack((out[:, 0].sigmoid(), out[:, 1].tanh(), out[:, 2]), dim=1)


def measure(head, x, t, geometry, weights, y):
    with torch.no_grad():
        out = head(x, t, geometry, weights)
        return dict(
            velocity_mae=float((out[:, :2] - y[:, :2]).abs().mean()),
            stop_accuracy=float(((out[:, 2] > 0) == y[:, 2].bool()).float().mean()),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("recordings", type=Path)
    parser.add_argument("weights")
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--dense-tail", type=int, default=0,
                        help="Keep every frame from the final N transitions")
    parser.add_argument("--corrective", type=Path,
                        help="Additional simulator roll-ins with expert action labels")
    parser.add_argument("--init-head", type=Path, help="Warm-start from a spatial VLA head")
    parser.add_argument("--learning-rate", type=float, default=0.003)
    args = parser.parse_args()
    if args.epochs < 1 or args.stride < 1:
        parser.error("--epochs and --stride must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if args.dense_tail < 0:
        parser.error("--dense-tail must be nonnegative")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(6010)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA but PyTorch cannot access it")
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    encoder, preprocess = clip.load(args.weights, device=device, jit=False)
    encoder.eval()
    with torch.inference_mode():
        anchors = F.normalize(
            encoder.encode_text(
                clip.tokenize(
                    ["Inspect the red station", "Inspect the blue station"]
                ).to(device)
            ).float()
        ).cpu()
    rows = []
    recordings = [(file, False) for file in sorted(args.recordings.glob("*.npz"))]
    if args.corrective is not None:
        additions = sorted(args.corrective.glob("*.npz"))
        if not additions:
            raise ValueError(f"No corrective trajectories in {args.corrective}")
        recordings.extend((file, True) for file in additions)
    for file, corrective in recordings:
        with np.load(file) as data, torch.inference_mode():
            if corrective:
                if not bool(data["corrective_labels"]):
                    raise ValueError(f"Missing corrective label provenance in {file}")
            elif str(data["reason"]) != "arrival":
                continue
            text = (
                encoder.encode_text(
                    clip.tokenize([str(data["instruction"])]).to(device)
                )
                .float()
                .cpu()
            )
            count = len(data["action"])
            idx = sorted(
                set(range(0, count, args.stride))
                | set(range(max(0, count - args.dense_tail), count))
                | {count - 1}
            )
            frames = data["rgb"][idx]
            images = torch.stack(
                [preprocess(crop) for frame in frames for crop in crops(frame)]
            )
            vectors = torch.cat(
                [
                    encoder.encode_image(batch.to(device)).float().cpu()
                    for batch in images.split(12)
                ]
            )
            commands = torch.tensor(data["action"][idx], dtype=torch.float32)
            stop = (commands.abs().sum(1) < 1e-6).float()
            geometry = torch.tensor(np.stack([marker_geometry(f) for f in frames]))
            weights = (
                (200 * (F.normalize(text) @ anchors.T)).softmax(-1).expand(len(idx), -1)
            )
            rows.append(
                (
                    int(data["layout"]),
                    F.normalize(vectors).reshape(-1, 3, 512),
                    F.normalize(text).expand(len(idx), -1),
                    geometry,
                    weights,
                    torch.column_stack((commands, stop)),
                )
            )
        print(file.name, flush=True)

    def split(residues):
        selected = [r for r in rows if r[0] % 6 in residues]
        return [torch.cat([r[i] for r in selected]).to(device) for i in (1, 2, 3, 4, 5)]

    train = split({0, 1, 2, 3})
    val = split({4})
    test = split({5})
    encode_seconds = time.perf_counter() - started
    training_started = time.perf_counter()
    head = ActionHead().to(device)
    if args.init_head is not None:
        head.load_state_dict(torch.load(args.init_head, map_location=device, weights_only=True))
    optim = torch.optim.AdamW(head.parameters(), lr=args.learning_rate)
    best = float("inf")
    (args.out / "model_type.txt").write_text("CLIP crops and marker geometry v2")
    history = []
    for epoch in range(args.epochs):
        out = head(*train[:-1])
        target = train[-1]
        stop_loss = F.binary_cross_entropy_with_logits(
            out[:, 2], target[:, 2], pos_weight=torch.tensor(4.0, device=device)
        )
        loss = F.mse_loss(out[:, :2], target[:, :2]) + stop_loss
        loss_value = float(loss.detach())
        if not math.isfinite(loss_value):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
        optim.zero_grad()
        loss.backward()
        optim.step()
        metrics = measure(head, *val)
        score = metrics["velocity_mae"] + 1 - metrics["stop_accuracy"]
        history.append(dict(epoch=epoch, train_loss=loss_value, **metrics))
        if score < best:
            best = score
            torch.save({k: v.cpu() for k, v in head.state_dict().items()}, args.out / "head.pt")
    head.load_state_dict(torch.load(args.out / "head.pt", weights_only=True))
    results = dict(
        train_frames=len(train[0]),
        validation_frames=len(val[0]),
        test_frames=len(test[0]),
        trainable_parameters=sum(p.numel() for p in head.parameters()),
        test=measure(head, *test),
        language_ablated=measure(
            head,
            test[0],
            torch.zeros_like(test[1]),
            test[2],
            torch.full_like(test[3], 0.5),
            test[-1],
        ),
        history=history,
        epochs=args.epochs,
        stride=args.stride,
        dense_tail=args.dense_tail,
        learning_rate=args.learning_rate,
        corrective=str(args.corrective) if args.corrective else None,
        initial_head=str(args.init_head) if args.init_head else None,
        device=device,
        feature_seconds=encode_seconds,
        optimizer_seconds=time.perf_counter() - training_started,
        peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
        peak_cuda_reserved_mib=torch.cuda.max_memory_reserved() / 2**20 if device == "cuda" else None,
    )
    (args.out / "metrics.json").write_text(json.dumps(results, indent=2))
    print(results["test"])


if __name__ == "__main__":
    main()
