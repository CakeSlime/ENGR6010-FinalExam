"""Behavior cloning on paired simulated trials with frozen CLIP spatial features."""

import argparse
import json
import math
import time
from pathlib import Path
import clip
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
        self.action = nn.Sequential(nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 3))

    def forward(self, vision, text):
        fused = self.visual(vision) * self.text(text).unsqueeze(1)
        out = self.action(fused.flatten(1))
        return torch.stack((out[:, 0].sigmoid(), out[:, 1].tanh(), out[:, 2]), dim=1)


def measure(head, x, t, y):
    with torch.no_grad():
        out = head(x, t)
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
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--stride", type=int, default=8)
    args = parser.parse_args()
    if args.epochs < 1 or args.stride < 1:
        parser.error("--epochs and --stride must be positive")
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
    rows = []
    for file in sorted(args.recordings.glob("*.npz")):
        with np.load(file) as data, torch.inference_mode():
            if str(data["reason"]) != "arrival":
                continue
            text = (
                encoder.encode_text(
                    clip.tokenize([str(data["instruction"])]).to(device)
                )
                .float()
                .cpu()
            )
            idx = sorted(
                set(range(0, len(data["action"]), args.stride)) | {len(data["action"]) - 1}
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
            rows.append(
                (
                    int(data["layout"]),
                    F.normalize(vectors).reshape(-1, 3, 512),
                    F.normalize(text).expand(len(idx), -1),
                    torch.column_stack((commands, stop)),
                )
            )
        print(file.name, flush=True)

    def split(residues):
        selected = [r for r in rows if r[0] % 6 in residues]
        return [torch.cat([r[i] for r in selected]).to(device) for i in (1, 2, 3)]

    train = split({0, 1, 2, 3})
    val = split({4})
    test = split({5})
    encode_seconds = time.perf_counter() - started
    training_started = time.perf_counter()
    head = ActionHead().to(device)
    optim = torch.optim.AdamW(head.parameters(), lr=0.003)
    best = float("inf")
    history = []
    for epoch in range(args.epochs):
        out = head(*train[:2])
        target = train[2]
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
        history=history,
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
