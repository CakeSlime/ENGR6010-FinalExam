#!/usr/bin/env bash
# Offline preflight and analysis, plus separately authorized stationary sensor capture.
set -euo pipefail
cd "$(dirname "$0")"
usage() {
    printf '%s\n' 'Usage: ./go2_lab.sh preflight | capture OUT | analyze CAPTURE OUT [--calibration FILE --scan FILE --commands FILE --target red|blue] | export CAPTURE ANALYSIS OUT.zip [--footage DIRECTORY]'
    exit 2
}
phase=${1:-}
lab_python=${GO2_LAB_PYTHON:-python3}
case "$phase" in
    preflight)
        printf '%s\n' 'Local check only. No DDS session or robot connection.'
        command -v ip >/dev/null || { echo 'Missing iproute2 (ip). Ask the lab supervisor.' >&2; exit 1; }
        if ! ip -brief address; then
            echo 'Address lookup unavailable here. Interface names from sysfs:'
            ls -1 /sys/class/net
        fi
        for executable in .venv-q1-gpu/bin/python .venv-q2-gpu/bin/python; do
            if [[ -x "$executable" ]]; then "$executable" -V; else echo "Missing offline interpreter: $executable"; fi
        done
        if [[ -z ${GO2_GROUP_ROOT:-} ]]; then
            echo 'Lab prerequisite pending: set GO2_GROUP_ROOT to the reviewed group checkout.'
            echo 'Use GO2_LAB_PYTHON for the approved SDK interpreter, and GO2_IFACE for the approved Ethernet NIC.'
            exit 0
        fi
        if [[ -n ${GO2_IFACE:-} ]]; then ip -brief address show dev "$GO2_IFACE"; fi
        timeout 25s "$lab_python" capture_go2_stationary.py --group-root "$GO2_GROUP_ROOT" --check-only || {
            status=$?
            printf '%s\n' 'Local SDK check failed. Use the supervisor-approved interpreter with SDK2, Cyclone DDS, NumPy, OpenCV and PyYAML. Check GO2_LAB_PYTHON and GO2_GROUP_ROOT.' >&2
            exit "$status"
        }
        ;;
    capture)
        [[ $# == 2 ]] || usage
        : "${GO2_GROUP_ROOT:?Set GO2_GROUP_ROOT to the reviewed group checkout}"
        : "${GO2_IFACE:?Set GO2_IFACE to the lab-approved Ethernet interface}"
        ip -brief address show dev "$GO2_IFACE"
        mkdir -p "$(dirname "$2")"
        [[ ! -e "$2" && ! -e "$2.preflight.log" ]] || { echo 'Choose a new capture path.' >&2; exit 1; }
        timeout --kill-after=4s 25s "$lab_python" capture_go2_stationary.py \
            --group-root "$GO2_GROUP_ROOT" --iface "$GO2_IFACE" --out "$2" \
            --seconds 8 --max-age-s 1 |& tee "$2.preflight.log"
        ;;
    analyze)
        [[ $# -ge 3 ]] || usage
        capture=$2
        out=$3
        shift 3
        calibration=
        scan=
        commands=
        target=red
        while (( $# )); do
            [[ $# -ge 2 ]] || usage
            case "$1" in
                --calibration) calibration=$2 ;;
                --scan) scan=$2 ;;
                --commands) commands=$2 ;;
                --target) target=$2 ;;
                *) usage ;;
            esac
            shift 2
        done
        [[ "$target" == red || "$target" == blue ]] || usage
        if [[ -n "$calibration$scan$commands" ]]; then
            [[ -n "$calibration" && -n "$scan" && -n "$commands" ]] || usage
        fi
        [[ -d "$capture" ]] || { echo "Capture directory missing: $capture" >&2; exit 1; }
        mkdir "$out"
        source env.sh
        export MPLCONFIGDIR="$out/.mpl"
        q1py=.venv-q1-gpu/bin/python
        q2py=.venv-q2-gpu/bin/python
        cp submission/evidence/model_manifest.json "$out/frozen_model_manifest.json"
        readarray -t model < <(python3 - "$out/frozen_model_manifest.json" <<'PY'
import json
from pathlib import Path
import sys

info = json.loads(Path(sys.argv[1]).read_text())
print(info["q1_selected"]["checkpoint"])
print(info["q2_selected"]["checkpoint"])
print(info["q2_selected"]["stop_probability_threshold"])
PY
)
        [[ ${#model[@]} == 3 ]] || { echo 'Invalid selected model manifest' >&2; exit 1; }
        failed=0
        if [[ -s "$capture/camera.jsonl" ]]; then
            for color in red blue; do
                if timeout --kill-after=5s 300s "$q2py" shadow_go2.py q2 "${model[1]}" \
                    "$capture/camera.jsonl" --target "$color" --q2-stop-threshold "${model[2]}" \
                    > "$out/q2_$color.jsonl.partial" 2> "$out/q2_$color.log"; then
                    mv "$out/q2_$color.jsonl.partial" "$out/q2_$color.jsonl"
                else
                    echo "Q2 $color failed. See $out/q2_$color.log." >&2
                    failed=1
                fi
            done
        else
            echo 'Q2 pending: camera.jsonl has no captured frames.' >&2
            failed=1
        fi
        if [[ -n "$calibration" ]]; then
            if "$q1py" go2_postlab.py prepare-q1 "$capture" "$out/q1_input" \
                    "$calibration" "$scan" "$commands" --target "$target" > "$out/q1_alignment.log" 2>&1; then
                if timeout --kill-after=5s 300s "$q1py" shadow_go2.py q1 "${model[0]}" \
                    "$out/q1_input/q1_capture.jsonl" --target "$target" \
                    > "$out/q1.jsonl.partial" 2> "$out/q1.log"; then
                    mv "$out/q1.jsonl.partial" "$out/q1.jsonl"
                else
                    echo "Q1 inference failed. See $out/q1.log." >&2
                    failed=1
                fi
                if [[ $(wc -l < "$out/q1_input/q1_capture.jsonl") -ge 23 ]]; then
                    if ! timeout --kill-after=5s 300s "$q1py" forecast.py "${model[0]}" "$out/q1_input" \
                        --platform cpu --all-layouts --out "$out/q1_forecast.json" \
                        > "$out/q1_forecast.log" 2>&1; then
                        echo "Q1 forecast failed. See $out/q1_forecast.log." >&2
                        failed=1
                    fi
                else
                    echo 'Q1 forecasting needs at least 23 aligned observations. Shadow outputs remain usable.'
                fi
            else
                echo "Q1 input alignment failed. See $out/q1_alignment.log." >&2
                failed=1
            fi
        else
            echo 'Q1 pending: supply the measured calibration, complete ranges and accepted-command timeline.'
        fi
        "$q1py" go2_postlab.py summarize "$capture" "$out"
        exit "$failed"
        ;;
    export)
        [[ $# == 4 || $# == 6 ]] || usage
        shift
        source env.sh
        .venv-q1-gpu/bin/python go2_postlab.py export "$@"
        ;;
    *) usage ;;
esac
