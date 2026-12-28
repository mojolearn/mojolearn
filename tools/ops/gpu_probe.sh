#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/gpu_probe.sh -- "<GPU model>|<driver>" of this machine's device, `unknown` for a word it cannot name:
# nvidia-smi, rocm-smi, or system_profiler and the macOS version (Metal's compiler is macOS's). THE ONE PROBE of the
# device whose model and driver decide whether an earlier verdict stands (the driver compiles what a process loads):
# tools/ops/native_checks_gpu_job.sh (the device checks' keys) and tools/release_changed.py (a verify column's units).
# Serial by nature: one question to one device.
m="" d=""
if command -v nvidia-smi > /dev/null 2>&1; then
    IFS=, read -r m d < <(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2> /dev/null | head -n 1)
elif command -v rocm-smi > /dev/null 2>&1; then
    m=$(rocm-smi --showproductname 2> /dev/null | sed -n 's/.*Card [Ss]eries:[[:space:]]*//p' | head -n 1)
    d=$(cat /sys/module/amdgpu/version 2> /dev/null \
        || rocm-smi --showdriverversion 2> /dev/null | sed -n 's/.*[Dd]river version:[[:space:]]*//p' | head -n 1)
elif [ "$(uname -s)" = Darwin ]; then
    m=$(system_profiler SPDisplaysDataType 2> /dev/null | sed -n 's/^ *Chipset Model: //p' | head -n 1)
    d=$(sw_vers -productVersion 2> /dev/null); d=${d:+macOS-$d}
fi
m=$(printf '%s' "$m" | sed 's/^ *//; s/ *$//'); d=$(printf '%s' "$d" | sed 's/^ *//; s/ *$//')
echo "${m:-unknown}|${d:-unknown}"
