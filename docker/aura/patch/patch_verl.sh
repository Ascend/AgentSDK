#!/usr/bin/env bash
set -e

echo "[patch_verl] patching verl for vLLM 0.16 compatibility"

VERL_ROOT=${VERL_ROOT:-/verl}
PATCH_FILE=${PATCH_FILE:-/home/work/AgentSDK/aura/third_party/patch/verl-vllm016.patch}

if [[ ! -d "${VERL_ROOT}/verl" || ! -f "${PATCH_FILE}" ]]; then
    echo "[patch_verl] error: verl source or patch file missing" >&2
    exit 1
fi

cd "${VERL_ROOT}"
if patch --fuzz=0 --dry-run -p1 < "${PATCH_FILE}" >/dev/null; then
    patch --fuzz=0 -p1 < "${PATCH_FILE}"
    echo "[patch_verl] done"
elif patch --fuzz=0 --dry-run -R -p1 < "${PATCH_FILE}" >/dev/null; then
    echo "[patch_verl] already applied"
else
    echo "[patch_verl] error: patch does not match verl source" >&2
    exit 1
fi
