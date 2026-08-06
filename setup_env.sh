#!/usr/bin/env bash
set -euo pipefail

VENV="${VENV:-.venv}"
SYS_PY=/usr/bin/python3
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
CUDSS_VERSION=0.8.0.10
PYPI=https://pypi.org/simple

die() { echo "error: $*" >&2; exit 1; }

[ "$(uname -m)" = aarch64 ] || die "expected aarch64, got $(uname -m)"
[ -e /etc/nv_tegra_release ] || die "not a Tegra device"
[ -x "$SYS_PY" ] || die "missing $SYS_PY"
"$SYS_PY" -c 'import sys; sys.exit(0 if sys.version_info[:2]==(3,10) else 1)' \
  || die "$SYS_PY not 3.10; wheels are cp310"
[ -f "$CUDA_HOME/include/cuda.h" ] || die "missing $CUDA_HOME/include/cuda.h"
[ -x "$CUDA_HOME/bin/ptxas" ] || die "missing $CUDA_HOME/bin/ptxas"

echo "==> venv $VENV"
[ -d "$VENV" ] || "$SYS_PY" -m venv "$VENV"
PIP="$VENV/bin/pip"
"$PIP" install --quiet --upgrade pip

echo "==> pinned deps"
"$PIP" install --quiet -r requirements.txt

echo "==> cuDSS (no-deps)"
"$PIP" install --quiet --no-deps --index-url "$PYPI" "nvidia-cudss-cu12==$CUDSS_VERSION"

echo "==> evict sbsa CUDA wheels"
"$PIP" uninstall -y nvidia-cublas-cu12 nvidia-cuda-nvrtc-cu12 2>/dev/null | grep -i successfully || true

SITE=$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')

echo "==> link libcudss -> torch/lib"
ln -sf "$SITE/nvidia/cu12/lib/libcudss.so.0" "$SITE/torch/lib/libcudss.so.0"

# triton wheel ships no CUDA headers, only ptxas-blackwell (sm_100+)
# missing -> fla "roll back to CPU" -> GDN on CPU, no error
echo "==> link cuda headers + ptxas -> triton backend"
TRITON_BACKEND="$SITE/triton/backends/nvidia"
ln -sfn "$CUDA_HOME/include" "$TRITON_BACKEND/include"
for bin in ptxas cuobjdump nvdisasm; do
  [ -x "$CUDA_HOME/bin/$bin" ] && ln -sf "$CUDA_HOME/bin/$bin" "$TRITON_BACKEND/bin/$bin"
done

echo "==> verify"
"$VENV/bin/python" verify_env.py "$@"
