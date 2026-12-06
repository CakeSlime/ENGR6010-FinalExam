"""Run one training process group with an absolute and a no-progress deadline."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import time


def stamp(path):
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return None


def stop(process):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        if sig == signal.SIGTERM:
            time.sleep(5)
    process.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seconds", type=float)
    parser.add_argument("idle_seconds", type=float)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if min(args.seconds, args.idle_seconds) <= 0 or not args.command:
        parser.error("Expected positive deadlines and a child command")
    interrupted = []

    def mark_interrupt(sig, _frame):
        interrupted.append(sig)

    signal.signal(signal.SIGTERM, mark_interrupt)
    signal.signal(signal.SIGINT, mark_interrupt)
    previous = stamp(args.metrics)
    start = progress = time.monotonic()
    child = subprocess.Popen(args.command, start_new_session=True)
    try:
        while child.poll() is None:
            now = time.monotonic()
            current = stamp(args.metrics)
            if current != previous:
                previous, progress = current, now
            if interrupted:
                return 128 + interrupted[0]
            if now - progress >= args.idle_seconds:
                print(f"Segment stalled for {args.idle_seconds:g}s without new metrics", flush=True)
                return 124
            if now - start >= args.seconds:
                print(f"Segment exceeded {args.seconds:g}s wall-time limit", flush=True)
                return 124
            time.sleep(0.25)
        return child.returncode if child.returncode >= 0 else 128 - child.returncode
    finally:
        if child.returncode != 0:
            stop(child)


if __name__ == "__main__":
    raise SystemExit(main())
