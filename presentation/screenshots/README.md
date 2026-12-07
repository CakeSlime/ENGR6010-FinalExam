# Rendered presentation previews

The numbered PNGs show each of the 16 scenes at the native 1920 × 1080 canvas size. The four overview sheets show the same scenes at the requested projector resolutions. Each overview preserves any bars added by proportional scaling.

| Resolution | Preview |
|---|---|
| 1280 × 720 | [Overview](overview-1280x720.jpg) |
| 1366 × 768 | [Overview](overview-1366x768.jpg) |
| 1920 × 1080 | [Overview](overview-1920x1080.jpg) |
| 1920 × 1200 | [Overview](overview-1920x1200.jpg) |

The full render check saved 56 scenes, builds and control states per resolution. It covers negative and positive symlog examples, three forecast horizons, the posterior view, navigation replays, both VLA heads on the original and swapped frames, and explicit offline inference fallback. The tests also check text rectangles and the canvas transform.

Use the [image export commands](../README.md#tests-and-image-export) to reproduce the full grid or write report figures.
