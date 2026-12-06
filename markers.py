"""Spatial color cues for the two physical marker colors, normalized to image size."""

import numpy as np


def marker_geometry(frame):
    rgb = frame.astype("float32") / 255.0
    result = []
    for channel in (0, 2):
        contrast = rgb[..., channel] - np.max(np.delete(rgb, channel, axis=2), axis=2)
        y, x = np.where(contrast > 0.12)
        h, w = contrast.shape
        if len(x) < 4:
            result.append([0.0] * 5)
            continue
        result.append(
            [
                1.0,
                2 * x.mean() / w - 1,
                2 * y.mean() / h - 1,
                (x.max() - x.min() + 1) / w,
                (y.max() - y.min() + 1) / h,
            ]
        )
    return np.asarray(result, "float32")
