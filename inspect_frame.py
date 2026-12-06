"""Score both instructions on one camera image. Never connects to a robot."""

import argparse
import json
import clip
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from torch.nn.functional import normalize
from markers import marker_geometry
from train_q2 import ActionHead, crops


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image", type=Path)
    p.add_argument("--head", default="runs/q2_spatial/head.pt")
    p.add_argument("--weights", default="ViT-B/32")
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.image.suffix == ".npz":
        with np.load(args.image) as episode:
            frame = episode["rgb"][0]
    else:
        frame = np.asarray(Image.open(args.image).convert("RGB"))
    encoder, preprocess = clip.load(args.weights, device="cpu", jit=False)
    head = ActionHead().eval()
    head.load_state_dict(torch.load(args.head, weights_only=True, map_location="cpu"))
    texts = ["Inspect the red station", "Inspect the blue station"]
    with torch.inference_mode():
        emb = normalize(encoder.encode_text(clip.tokenize(texts)).float())
        for mirror in (False, True):
            view = np.ascontiguousarray(frame[:, ::-1] if mirror else frame)
            vis = normalize(
                encoder.encode_image(
                    torch.stack([preprocess(c) for c in crops(view)])
                ).float()
            )
            geo = torch.tensor(marker_geometry(view))
            output = head(
                vis.expand(2, -1, -1),
                emb,
                geo.expand(2, -1, -1),
                (200 * emb @ emb.T).softmax(-1),
            )
            for text, values in zip(texts, output):
                stop = bool(values[2] > 0)
                print(
                    json.dumps(
                        dict(
                            mirrored=mirror,
                            instruction=text,
                            stop=stop,
                            requested_vx_mps=0.0 if stop else 0.22 * float(values[0]),
                            requested_yaw_radps=0.0
                            if stop
                            else 0.45 * float(values[1]),
                        )
                    )
                )


if __name__ == "__main__":
    main()
