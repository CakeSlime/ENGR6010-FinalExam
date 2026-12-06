#!/usr/bin/env bash
# Run from this directory. Installs only into new/existing project venvs.
set -eu
mkdir -p .external
fetch() {
  dest=".external/$1"
  if [ ! -e "$dest" ]; then
    git clone --depth 1 "$2" "$dest"
  fi
  if [ "$(git -C "$dest" rev-parse HEAD)" != "$3" ]; then
    git -C "$dest" fetch --depth 1 origin "$3"
    git -C "$dest" checkout --detach "$3"
  fi
}
fetch go2 https://github.com/syswonder/robot-unitree-go2-mujoco d6e54647541fb7b048db5d9817457ee11d0e2cf9
fetch dreamerv3 https://github.com/danijar/dreamerv3 e01491fad6434b2245a3b8ca201dd7faedcc458c
fetch CLIP https://github.com/openai/CLIP d05afc436d78f1c48dc0dbf8e5980a9d471f35f6
python3.12 -m venv .venv-q1
python3.12 -m venv .venv-q2
.venv-q1/bin/pip install -r requirements-q1-cpu.txt
.venv-q2/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-q2-cpu.txt
