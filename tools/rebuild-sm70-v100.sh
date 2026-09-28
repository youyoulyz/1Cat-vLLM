#!/usr/bin/env bash
#
# Source-build 1cat-vllm for SM70 / Tesla V100.
#
# Targets hosts where CUDA 12.8 is the newest installed toolkit that still
# supports compute capability 7.0. It encodes the three host workarounds
# documented in SM70_VLLM_V100_ENV_BUILD_LOG_20260928.md:
#
#   B1  glibc >= 2.41 declares the C23 *pi math functions as noexcept(true),
#       which conflicts with CUDA < 12.9 crt/math_functions.h and aborts CUDA
#       compiler identification. A shadow bits/mathcalls.h is generated on
#       demand and injected through NVCC_PREPEND_FLAGS.
#   B2  An NFS-owned checkout is rejected by git ("dubious ownership"), which
#       breaks setuptools_scm and the CMake FetchContent clones. A
#       build-scoped XDG_CONFIG_HOME supplies safe.directory, because the
#       version backend strips every GIT_* environment variable.
#   B3  The build temp tree must not live on an NFS checkout. It defaults to a
#       directory beside the virtualenv, i.e. wherever the venv lives.
#
# Usage:
#   tools/rebuild-sm70-v100.sh [extra uv pip arguments...]
#
# Overrides:
#   CUDA_HOME              toolkit to compile with    default /usr/local/cuda-12.8
#   VLLM_VENV              env to install into        default <repo>/.venv
#   TORCH_CUDA_ARCH_LIST   cubin targets              default 7.0
#   MAX_JOBS               parallel compile jobs      default 6
#   ONECAT_SHIM_DIR        generated shim location    default <repo>/.build-shims
#   ONECAT_TMPDIR          build temp dir             default <venv-parent>/.1cat-build-tmp
#   ONECAT_FORCE           set to skip the in-use check below
#
# Note: each run recompiles from scratch. setuptools allocates a fresh build
# temp directory per invocation, so there is no incremental object reuse.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VLLM_VENV:-${REPO_ROOT}/.venv}"
CUDA_ROOT="${CUDA_HOME:-/usr/local/cuda-12.8}"
ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.0}"
JOBS="${MAX_JOBS:-6}"
SHIM_DIR="${ONECAT_SHIM_DIR:-${REPO_ROOT}/.build-shims}"

VENV_REAL="$(readlink -f "${VENV}")"
TMP_DIR="${ONECAT_TMPDIR:-$(dirname "${VENV_REAL}")/.1cat-build-tmp}"

PYTHON="${VENV_REAL}/bin/python"
NVCC="${CUDA_ROOT}/bin/nvcc"
GLIBC_MATHCALLS="/usr/include/x86_64-linux-gnu/bits/mathcalls.h"

fail() {
  echo "rebuild-sm70-v100: $*" >&2
  exit 1
}

note() {
  echo "rebuild-sm70-v100: $*"
}

command -v uv >/dev/null 2>&1 || fail "uv not found on PATH"
[ -x "${PYTHON}" ] || fail "no interpreter at ${PYTHON}; create it with 'uv venv --python 3.12 ${VENV}'"
[ -x "${NVCC}" ] || fail "no nvcc at ${NVCC}; set CUDA_HOME to a CUDA 12.x toolkit"

# The build relinks vllm/*.so in place. A process that already imported those
# libraries has them mapped, and overwriting a mapped file in place can kill
# it, so refuse while anything else is running out of this environment.
if [ -z "${ONECAT_FORCE:-}" ]; then
  BUSY="$(pgrep -a -f -- "${VENV_REAL}/bin/python" 2>/dev/null | grep -v -e 'rebuild-sm70-v100' -e 'pgrep' || true)"
  if [ -n "${BUSY}" ]; then
    echo "${BUSY}" >&2
    fail "the above process(es) are running from ${VENV_REAL}; stop them first, or set ONECAT_FORCE=1 to build anyway"
  fi
fi

read -r NVCC_MAJOR NVCC_MINOR <<<"$("${NVCC}" --version \
  | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1 \2/p' | tail -n 1)"
[ -n "${NVCC_MAJOR:-}" ] || fail "could not parse the nvcc version from ${NVCC}"
if [ "${NVCC_MAJOR}" -gt 12 ]; then
  fail "nvcc ${NVCC_MAJOR}.${NVCC_MINOR} dropped pre-7.5 offline compilation; CUDA 12.9 or older is required for compute capability 7.0"
fi
note "nvcc ${NVCC_MAJOR}.${NVCC_MINOR} from ${CUDA_ROOT}"

# B3: keep the object tree off the checkout filesystem.
mkdir -p "${TMP_DIR}"
TMP_DEV="$(stat -c %d "${TMP_DIR}" 2>/dev/null || true)"
REPO_DEV="$(stat -c %d "${REPO_ROOT}" 2>/dev/null || true)"
if [ -n "${TMP_DEV}" ] && [ "${TMP_DEV}" = "${REPO_DEV}" ]; then
  note "WARNING: build temp ${TMP_DIR} is on the checkout filesystem."
  note "         If the checkout is on NFS this build will be extremely slow (see B3)."
fi

export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"

# B1: probe whether the glibc/CUDA C23 conflict is present, and only then
# install the shadow header. On a host with CUDA >= 12.9 or glibc < 2.41 the
# probe succeeds and no shim is generated.
PROBE_DIR="$(mktemp -d)"
trap 'rm -rf "${PROBE_DIR}"' EXIT

cat > "${PROBE_DIR}/probe.cu" <<'PROBE'
#include <math.h>
__global__ void onecat_c23_probe() {}
PROBE

if "${NVCC}" -std=c++17 -gencode "arch=compute_70,code=sm_70" \
     -Wno-deprecated-gpu-targets -c "${PROBE_DIR}/probe.cu" -o "${PROBE_DIR}/probe.o" \
     >/dev/null 2>&1; then
  note "C23 math declaration conflict not present; building without the B1 shim"
else
  [ -f "${GLIBC_MATHCALLS}" ] || fail "CUDA compiler probe failed and ${GLIBC_MATHCALLS} is missing; cannot apply the B1 shim"

  SHIM_HEADER="${SHIM_DIR}/glibc-c23/include/bits/mathcalls.h"
  mkdir -p "$(dirname "${SHIM_HEADER}")"
  sed 's|^#if __GLIBC_USE (IEC_60559_FUNCS_EXT_C23)$|#if 0 /* 1cat SM70 build shim: conflicts with CUDA < 12.9 crt/math_functions.h on glibc >= 2.41 */|' \
    "${GLIBC_MATHCALLS}" > "${SHIM_HEADER}"

  patched="$(grep -c '1cat SM70 build shim' "${SHIM_HEADER}" || true)"
  [ "${patched}" -eq 2 ] || fail "expected 2 substitutions in ${GLIBC_MATHCALLS}, got ${patched}; glibc layout changed and the B1 shim must be re-derived"

  NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:+${NVCC_PREPEND_FLAGS} }-I${SHIM_DIR}/glibc-c23/include"
  export NVCC_PREPEND_FLAGS
  note "B1 shim generated at ${SHIM_HEADER}"
fi

# B2: git's safe.directory, scoped to this build only.
mkdir -p "${SHIM_DIR}/gitconfig/git"
cat > "${SHIM_DIR}/gitconfig/git/config" <<'GITCONFIG'
[safe]
	directory = *
GITCONFIG

note "repo      ${REPO_ROOT}"
note "venv      ${VENV_REAL}"
note "tmpdir    ${TMP_DIR}"
note "arch list ${ARCH_LIST}, MAX_JOBS=${JOBS}"

cd "${REPO_ROOT}"
XDG_CONFIG_HOME="${SHIM_DIR}/gitconfig" \
CUDA_HOME="${CUDA_ROOT}" \
TORCH_CUDA_ARCH_LIST="${ARCH_LIST}" \
MAX_JOBS="${JOBS}" \
TMPDIR="${TMP_DIR}" \
uv pip install --python "${PYTHON}" -e . --no-build-isolation --torch-backend=cu128 "$@"

note "build finished; verifying the installed stack"
"${PYTHON}" - <<'VERIFY'
import torch, vllm, flash_attn_v100

print("torch           ", torch.__version__, "| cuda", torch.version.cuda)
print("vllm            ", vllm.__version__)
print("flash_attn_v100 ", flash_attn_v100.__version__)
print("arch_list       ", torch.cuda.get_arch_list())
print("devices         ", torch.cuda.device_count())
VERIFY
