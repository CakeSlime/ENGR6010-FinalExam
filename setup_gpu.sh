#!/usr/bin/env bash
# Run from the project root. Installs only into project GPU venvs.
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
python3.12 -m venv .venv-q1-gpu
python3.12 -m venv .venv-q2-gpu
.venv-q1-gpu/bin/python -m pip install -r requirements-q1-gpu.txt
.venv-q2-gpu/bin/python -m pip install -r requirements-q2-gpu.txt
.venv-q1-gpu/bin/python -m pip check
.venv-q2-gpu/bin/python -m pip check
weights_dir=.external/weights
weights="$weights_dir/ViT-B-32.pt"
checksum=40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af
mkdir -p "$weights_dir"
verify_weights() {
  printf '%s  %s\n' "$checksum" "$1" | sha256sum --check
}
if [ ! -f "$weights" ]; then
  curl --fail --location --retry 2 \
    "https://openaipublic.azureedge.net/clip/models/$checksum/ViT-B-32.pt" \
    -o "$weights.part"
  verify_weights "$weights.part"
  mv "$weights.part" "$weights"
fi
verify_weights "$weights"
