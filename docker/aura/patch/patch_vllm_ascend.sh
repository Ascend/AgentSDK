#!/usr/bin/env bash
set -e

echo "[patch_vllm_ascend] patching vllm-ascend for one-step-off mode"

ASCEND_PKG=$(python3 -c "import vllm_ascend, os; print(os.path.dirname(vllm_ascend.__file__))")
PATCH_FILE=/home/work/AgentSDK/aura/third_party/patch/vllm-ascend.patch
if [ -n "$ASCEND_PKG" ] && [ -f "$PATCH_FILE" ]; then
    cd "$ASCEND_PKG"
    if patch --fuzz=0 --dry-run -p1 < "$PATCH_FILE" >/dev/null; then
        patch --fuzz=0 --no-backup-if-mismatch -p1 < "$PATCH_FILE"
        echo "[patch_vllm_ascend] done"
    elif patch --fuzz=0 --dry-run -R -p1 < "$PATCH_FILE" >/dev/null; then
        echo "[patch_vllm_ascend] already applied"
    else
        echo "[patch_vllm_ascend] error: patch does not match vllm-ascend source" >&2
        exit 1
    fi
else
    echo "[patch_vllm_ascend] error: package or patch file missing (ASCEND_PKG=${ASCEND_PKG:-<empty>})" >&2
    exit 1
fi
