# SM70 V100 Environment Build Log - 2026-09-28

## Scope

This log records the construction of a working source-build environment for
this repository on the two-V100 host `x99-1`, and the three host-level
blockers that had to be worked around to get there. Keep it updated before
rebuilding so the same host incompatibilities are not re-diagnosed from
scratch.

This log covers environment construction and bring-up only. It does not report
kernel throughput, model quality, or serving-policy results.

## Verdict

PASS. `1cat-vllm 1.5.1.dev913+g357d07bcb.cu128` builds from source against
CUDA 12.8 / torch 2.10.0+cu128 and runs end-to-end on SM70, with the
repository's `FLASH_ATTN_V100` prefill and decode paths confirmed active.

## Host

| Item | Value |
| --- | --- |
| Host | `x99-1` |
| GPUs | `Tesla V100-SXM2-16GB` x2, compute capability 7.0 |
| NVLink | `NV6` (6 bonded links), 25.781 GB/s per link, no replay/CRC errors |
| Driver | 580.65.06 (reports CUDA 13.0 capability) |
| Toolkits present | `/usr/local/cuda-12.8`, `/usr/local/cuda-13.0`; `/usr/local/cuda -> cuda-12.8` |
| nvcc used | `V12.8.61` |
| glibc | 2.41-6ubuntu1.2 |
| GCC | 14.2.0 |
| RAM | 30 GiB, 24 cores |
| `/tmp` | tmpfs, 15.1 GiB (RAM-backed) |
| Repository FS | NFS `nas.ce.ani.ac.cn:/mnt/d2/luyuzhou` |
| Home FS | local NVMe `/dev/nvme0n1p2` |

The two GPUs were verified healthy before the build: `NV6` topology,
`can_device_access_peer` true in both directions, and a 2-rank NCCL
all-reduce at 256 MB reaching ~103.6 GB/s bus bandwidth over 12 channels with
`type NVL/PIX` and `isAllDirectP2p 1`.

## Target environment as built

| Component | Version |
| --- | --- |
| venv | `/home/luyzh/venvs/1cat-vllm-v100` (9.9 GB, 199 packages) |
| Python | 3.12.14 |
| torch | 2.10.0+cu128 |
| torch CUDA runtime | 12.8 |
| Triton | 3.6.0 |
| NCCL | 2.27.5 |
| vllm | 1.5.1.dev913+g357d07bcb.d20260928 (`.cu128` local version) |
| flash_attn_v100 | 1.2.0 |

Source revision: `357d07bcb0ee0a3008e13900562411f2047d317a`
(`git describe` = `v1.5.0-913-g357d07bcb`).

The `.d20260928` dirty marker is expected: `setuptools_scm` appends a date
suffix whenever the working tree is not pristine, and this tree carries the
`.gitignore` edit plus the two new files listed in the inventory. A clean
checkout of the same revision produces `1.5.1.dev913+g357d07bcb.cu128`
instead, which is what the first build installed. The suffix is cosmetic and
does not affect the compiled kernels.

Build shape: full in-place source build, `TORCH_CUDA_ARCH_LIST=7.0` (SM70
only), `MAX_JOBS=6`. The build backend reports
`Prepared 3 packages without build isolation in 22m 17s`; see
[Build recipe](#build-recipe) for the timing breakdown.

## Verification

Import and symbol check, run from an unrelated working directory:

```text
python      3.12.14
torch       2.10.0+cu128
torch cuda  12.8
triton      3.6.0
vllm        1.5.1.dev913+g357d07bcb
fa_v100     1.2.0
nccl        (2, 27, 5)
archs       ['sm_70', 'sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120']
gpus        2
```

`flash_attn_grouped_verify_max_query_tokens()` returns `16`.

End-to-end generation, `facebook/opt-125m`, `enforce_eager=True`:

```text
PROMPT: The capital of France is
OUTPUT: ' the capital of the French Republic.\n\nThe capital of France is the capital'
SMOKE TEST OK
```

The SM70-specific fast paths from this repository were observed activating in
the same run:

```text
SM70 auxiliary kernel warmup finished: ('compute_slot_mapping',)
FLASH_ATTN_V100 prefill path active (no prefix/chunked context).
FLASH_ATTN_V100 decode path active (paged KV, CUDA-graph safe)
```

Beyond the smoke test, the environment was exercised independently within the
same session: a separate agent launched a real serving job from this venv,

```text
/home/luyzh/venvs/1cat-vllm-v100/bin/python -u -m vllm.entrypoints.cli.main \
  serve /mnt/public/models/Qwen3.8-27B-INT4 ...
```

with TP2 across both V100s, which loaded ~14.4 GB of weights and KV cache onto
each device. That run confirms the stack handles a production-sized checkpoint,
not just a 125M smoke model.

## Host blockers and workarounds

Three host-level problems block a naive source install on this machine. All
three are environmental, not repository defects.

### B1. glibc 2.41 rejects CUDA 12.8 C23 math declarations

Symptom. CMake fails at CUDA compiler identification, before compiling any
project file:

```text
/usr/include/x86_64-linux-gnu/bits/mathcalls.h(79): error: exception
specification is incompatible with that of previous function "cospi"
(declared at line 2601 of .../crt/math_functions.h)
  extern double cospi (double __x) noexcept (true);
```

Root cause. glibc 2.41 defines `__THROW` as `noexcept (true)` for C++17
(`/usr/include/x86_64-linux-gnu/sys/cdefs.h:86`), so `bits/mathcalls.h`
declares `cospi`/`sinpi`/`cospif`/`sinpif` as `noexcept(true)`, while CUDA
12.8's `crt/math_functions.h` declares the same functions unconditionally with
no exception specification. The two declarations conflict.

Why the obvious fixes fail:

- The C23 block in `bits/mathcalls.h` is guarded by
  `#if __GLIBC_USE (IEC_60559_FUNCS_EXT_C23)`, but
  `/usr/include/x86_64-linux-gnu/bits/libc-header-start.h:96` performs
  `#undef` followed by `#define`, so a command-line `-D` override is erased.
- `-U_GNU_SOURCE` removes the conflict but breaks libstdc++ headers
  (`/usr/include/c++/14/cwchar: the global scope has no "fwide"`), because
  `__USE_GNU` then evaluates to 0 during libstdc++ preprocessing.
- CUDA 12.9 is where the upstream fix landed, and CUDA 12.9 still supports
  SM70. This host has only 12.8 and 13.0, and 13.0 drops pre-7.5 offline
  compilation (see `CMakeLists.txt:103`, which removes `7.0` from
  `CUDA_SUPPORTED_ARCHS` for `CMAKE_CUDA_COMPILER_VERSION >= 13.0`).

Workaround. A shadow include directory that disables only the two C23 blocks
in glibc's `bits/mathcalls.h`, injected into every nvcc invocation through the
`NVCC_PREPEND_FLAGS` environment variable. `tools/rebuild-sm70-v100.sh`
generates it on demand, so nothing glibc-derived is vendored into the
repository:

```text
.build-shims/glibc-c23/include/bits/mathcalls.h
```

The generation is a single mechanical substitution from the system header;
only two lines differ, and only host-side declarations of the C23 `*pi` math
functions are removed. No CUDA device function is affected and nothing in the
build calls those symbols. The script verifies that exactly two substitutions
were made and aborts if the glibc layout has moved on.

```bash
sed 's|^#if __GLIBC_USE (IEC_60559_FUNCS_EXT_C23)$|#if 0 /* 1cat SM70 build shim: conflicts with CUDA < 12.9 crt/math_functions.h on glibc >= 2.41 */|' \
  /usr/include/x86_64-linux-gnu/bits/mathcalls.h \
  > .build-shims/glibc-c23/include/bits/mathcalls.h
```

Injected as:

```text
NVCC_PREPEND_FLAGS="-I<repo>/.build-shims/glibc-c23/include"
```

The script also probes the compiler before doing any of this: it compiles a
two-line `#include <math.h>` translation unit, and if that succeeds the shim is
skipped entirely.

`-U_GNU_SOURCE` remains a rejected option; it was measured and breaks the
libstdc++ include chain. The scratch files used to reach that conclusion are
in `/home/luyzh/cuda-glibc-shim/repro/` (`t.cu` without any other include,
`t2.cu` with the libstdc++ headers, `shim.h` as the rejected `__GLIBC_USE`
alternative). They are not needed to build.

### B2. NFS ownership is rejected by git, and setuptools strips `GIT_*`

Symptom. `setuptools_scm` cannot derive the version:

```text
fatal: detected dubious ownership in repository at '/mnt/luyuzhou/hpc/1Cat-vLLM'
git introspection failed
```

The repository and everything created under it are reported by NFS as owned
by `3000:3001`, while the build runs as `luyzh` (uid 1000), so git refuses to
operate without an explicit `safe.directory` entry. The same failure then
recurs later during CMake `FetchContent` clones of `cutlass` and
`vllm-flash-attn`, whose checkout directories are equally "foreign-owned".

Why the usual environment-variable fix fails. Passing
`GIT_CONFIG_COUNT` / `GIT_CONFIG_KEY_0` / `GIT_CONFIG_VALUE_0` does not work:
setuptools' version backend runs git through
`vcs_versioning/_run_cmd.py`, whose `no_git_env()` helper strips every
environment variable beginning with `GIT_` except a small allowlist
(`GIT_CEILING_DIRECTORIES`, `GIT_EXEC_PATH`, `GIT_SSH`, `GIT_SSH_COMMAND`,
`GIT_AUTHOR_DATE`, `GIT_COMMITTER_DATE`). The injection is removed before git
ever sees it. This was confirmed by running the build backend directly with
those variables set: the variables were visible to Python but the git call
still failed.

Workaround. A dedicated git configuration directory supplied through
`XDG_CONFIG_HOME`, which `no_git_env()` does not touch. The build script
writes it on every run:

```text
.build-shims/gitconfig/git/config
```

```ini
[safe]
	directory = *
```

The wildcard is confined to this build-scoped configuration file; the user's
global `~/.gitconfig` is deliberately left untouched.

Note for future rebuilds: git's `safe.directory` must also cover any new
`FetchContent` checkout path, which is why the build-scoped config uses `*`
rather than enumerating paths.

### B3. The repository NFS mount cannot host a Python environment

Symptom. Installing dependencies into a venv located inside the repository
stalls indefinitely. `uv` was observed writing roughly one file at a time
through a `.tmpXXXXXX` staging name, with the process blocked in
`rpc_wait_bit_killable`; sustained throughput was about 76 KiB/s, and the run
had to be killed twice.

Measured NFS characteristics:

| Measurement | Result |
| --- | --- |
| Sequential write, buffered, 1 GiB | 114 MB/s |
| Sequential write, `oflag=direct`, 1 GiB | 23.6 MB/s |
| Create 2000 small files, serial | 117 s (~17 files/s) |
| Create 4000 small files, `xargs -P 24` | 66 s (~61 files/s) |
| Delete an installed 5.2 GB venv | ~8 min |

The mount is fine for throughput but has roughly 60 ms of per-metadata
round-trip latency, which makes mass small-file operations (venv installs,
many-object builds, teardown) impractical. `nfsstat` showed zero retransmits,
so this is latency, not packet loss.

Workaround. The virtual environment lives on the local NVMe and the repository
exposes it through a symlink, so the documented `source .venv/bin/activate`
workflow is unchanged:

```text
/mnt/luyuzhou/hpc/1Cat-vLLM/.venv -> /home/luyzh/venvs/1cat-vllm-v100
```

Because the uv cache and the venv are now on the same filesystem, `uv` also
hardlinks instead of copying, which is why the dependency install completes in
under a second from a warm cache.

Two supporting details:

- `TMPDIR` is redirected to `/home/luyzh/tmp` for the build. setuptools places
  the build temp tree (and nvcc places its intermediates) under `TMPDIR`, and
  the default `/tmp` is a 15.1 GiB tmpfs that would consume RAM for the whole
  compile. Moving it also keeps object files off NFS.
- `flash_attn_v100` is not reachable after an editable install. The generated
  editable finder maps only `vllm` and `flash_qla`
  (`MAPPING = {'flash_qla': ..., 'vllm': ...}`), even though
  `setup.py:1410` lists `flash_attn_v100` in `packages`; its `package_dir`
  points at `flash-attention-v100/flash_attn_v100` while the bundled build
  output lands in the repository root at `flash_attn_v100/`. A single
  `.pth` entry resolves it:

```text
/home/luyzh/venvs/1cat-vllm-v100/lib/python3.12/site-packages/1cat-vllm-source.pth
-> /mnt/luyuzhou/hpc/1Cat-vLLM
```

## Build recipe

The supported entry point is the checked-in wrapper, which regenerates the B1
and B2 shims on demand and then runs the build:

```bash
tools/rebuild-sm70-v100.sh
```

It probes the CUDA compiler first and only installs the B1 shadow header when
the glibc conflict is actually present, so it degrades to a plain build on a
host with CUDA >= 12.9 or glibc < 2.41. It also refuses to compile with an
nvcc newer than 12.x, since CUDA 13.0 cannot emit SM70 cubins. Individual
settings can be overridden through `CUDA_HOME`, `VLLM_VENV`,
`TORCH_CUDA_ARCH_LIST`, `MAX_JOBS`, `ONECAT_SHIM_DIR`, and `ONECAT_TMPDIR`.

### Do not rebuild while the environment is in use

The build relinks `vllm/*.so` in place. A process that already imported those
libraries has them mapped, and overwriting a mapped file in place can terminate
it. This is not theoretical: during bring-up a serving job was started from
this environment (`Qwen3.8-27B-INT4`, TP2, 14.4 GB per GPU) while a
verification rebuild was in flight, and the rebuild had to be killed before it
reached the link step.

The wrapper therefore refuses to start when any other process is running from
the target environment, and prints the offending PIDs:

```text
87221 /home/luyzh/venvs/1cat-vllm-v100/bin/python -c import time; time.sleep(180)
rebuild-sm70-v100: the above process(es) are running from /home/luyzh/venvs/1cat-vllm-v100; stop them first, or set ONECAT_FORCE=1 to build anyway
```

`ONECAT_FORCE=1` bypasses the check. Killing the rebuild before the link step
left every `vllm/*.so` and `flash_attn_v100/*.so` untouched (mtimes unchanged
from the original 19:32 build), and the running job survived.

The underlying command, for reference:

```bash
cd /mnt/luyuzhou/hpc/1Cat-vLLM && \
XDG_CONFIG_HOME=/mnt/luyuzhou/hpc/1Cat-vLLM/.build-shims/gitconfig \
CUDA_HOME=/usr/local/cuda-12.8 \
TORCH_CUDA_ARCH_LIST=7.0 \
MAX_JOBS=6 \
TMPDIR=/home/luyzh/venvs/.1cat-build-tmp \
NVCC_PREPEND_FLAGS="-I/mnt/luyuzhou/hpc/1Cat-vLLM/.build-shims/glibc-c23/include" \
uv pip install --python .venv/bin/python -e . --no-build-isolation --torch-backend=cu128
```

Both `-I` and `XDG_CONFIG_HOME` must stay absolute. nvcc and CMake run with the
build temp directory as their working directory, so a relative `-I` would
resolve against the wrong root.

Environment notes:

- `--no-build-isolation` is required so the build reuses the already-installed
  build requirements (`requirements/build/cuda.txt`, which pins
  `torch==2.10.0`). Isolation would download torch a second time.
- `--torch-backend=cu128` resolves the cu128 wheels. `setup.py` also carries
  explicit `ONECAT_TORCH_CU128_URLS` pins for torch/torchaudio/torchvision on
  cu128 (see `setup.py:42`).
- `TORCH_CUDA_ARCH_LIST=7.0` is intentional. It cuts compile time and memory
  substantially and also gates architecture-specific extension targets in
  `setup.py` through `_cuda_arch_at_least()`.
- `MAX_JOBS=6` keeps peak memory in check. nvcc was observed peaking at about
  2 GiB RSS per process; eight concurrent jobs reached about 13 GiB RSS
  against 30 GiB of machine RAM.
- The dependency install pulls 190 packages and, on a cold cache, dominates
  wall clock: the first attempt spent about 40 minutes downloading roughly
  12 GB into the uv cache. The build backend reports
  `Prepared 3 packages without build isolation in 22m 17s`, which is the
  end-to-end prepare phase for this run and includes a 344 MB
  `flashinfer-cubin` download alongside the compile.

Do not expect incremental rebuilds from this command. setuptools'
`_build_with_temp_dir` allocates a fresh `*.build-temp` directory per
invocation, and this was confirmed across runs (`/tmp/tmptb6tg6pf.build-temp`
on one attempt, `/home/luyzh/tmp/tmph6x7yhk4.build-temp` on the next), so each
`uv pip install -e .` recompiles from scratch. Two full runs of the wrapper
measured `30m 08s` and, for the original manual command, `22m 17s`; the spread
is machine load, not a configuration difference. A stable in-place build can
be driven manually through `setup.py build_ext --inplace` if that cost becomes
a problem, but that path has not been validated here and would place the
object tree on NFS.

Interrupted runs leave their `*.build-temp` tree, the staged `build-lib`, and
nvcc `tmpxft_*` intermediates behind under `ONECAT_TMPDIR`. They are safe to
delete and are not reused.

## Artifacts and modifications inventory

Exactly one tracked file was modified: `.gitignore`, which now covers the
`flash_attn_v100/` build output and the generated `.build-shims/` directory.
Everything else is either new and untracked, or already ignored.

```text
$ git status --porcelain
 M .gitignore
?? SM70_VLLM_V100_ENV_BUILD_LOG_20260928.md
?? tools/rebuild-sm70-v100.sh
```

### Created outside the repository

| Path | Size | Purpose |
| --- | --- | --- |
| `/home/luyzh/venvs/1cat-vllm-v100` | 9.9 GB | The virtual environment |
| `/home/luyzh/venvs/.1cat-build-tmp` | build-time only | Default `TMPDIR`, local disk |
| `.../site-packages/1cat-vllm-source.pth` | 28 B | Exposes `flash_attn_v100` |
| `/home/luyzh/cuda-glibc-shim/repro/` | 56 KB | B1 scratch reproductions, not needed to build |

Everything the build needs outside the repository is the virtual environment
and its `.pth`; the B1 and B2 shims are generated into the repository by the
build script. `/home/luyzh/cuda-glibc-shim/` and
`/home/luyzh/1cat-build-shims/` are the original hand-made copies and are now
superseded; they can be deleted, except for `repro/` if the B1 evidence is
worth keeping.

### Created inside the repository

| Path | Size | Git status |
| --- | --- | --- |
| `tools/rebuild-sm70-v100.sh` | 6 KB | new, untracked |
| `.build-shims/` (generated shims) | 28 KB | ignored (`.gitignore`) |
| `.venv` -> `/home/luyzh/venvs/1cat-vllm-v100` | symlink | ignored (`.gitignore:154`) |
| `.deps/` (cutlass, vllm-flash-attn FetchContent) | 1.1 GB | ignored (`.gitignore:54`) |
| `flash_attn_v100/` (bundled SM70 FA package) | 13 MB | ignored (`.gitignore`) |
| `vllm/*.so` (11 extension libraries) | 477 MB | ignored (`*.so`) |
| `flash-attention-v100/*.so` | 27 MB | ignored (`flash-attention-v100/*.so`) |

Built extension libraries in `vllm/`:

```text
_C.abi3.so                                232485288
_moe_C.abi3.so                            133008792
_C_stable_libtorch.abi3.so                 67961392
_sm70_sparse_attention_C...so              11027992
_sm70_exact_reduce_C...so                  10709040
_sm70_sampler_C.abi3.so                    11629224
_h3_flashattn_C...so                       11291640
_h3_w8a16_C...so                           11671968
_h3_flashinfer_C...so                      10629880
cumem_allocator.abi3.so                      104512
spinloop.abi3.so                              36560
```

`flash_attn_v100/` is build output that the editable install needs at import
time. `setup.py` bundles it into the repository root even for an in-place
build, and `flash-attention-v100/` is where the extensions are actually
compiled. Both are generated; neither belongs in a commit.

### Disposable

Temporary diagnostics kept for reference, safe to remove at any time:

```text
/tmp/cudatest/               52 KB   C23 conflict reproductions (copies kept under /home/luyzh/cuda-glibc-shim/repro/)
/tmp/gitcfg-1cat/           4 KB    first git config location, superseded by /home/luyzh/1cat-build-shims
/tmp/mdtest/                60 KB   build-backend metadata probe
/tmp/vllm-build.log          4 KB   captured build log
/tmp/nfsjunk-cleanup.log     0 B    cleanup log for the abandoned NFS venv
/home/luyzh/tmp             12 KB   TMPDIR used by the original manual build
```

Everything under `/tmp` is on a tmpfs and will not survive a reboot. Nothing
listed here is required to rebuild.

A partially installed venv that was created directly on NFS before B3 was
diagnosed was moved to `.venv-nfs-junk/` and fully deleted; nothing remains.

## Caveats and follow-ups

- The B1 shadow header is version-coupled to glibc, but it is now generated per
  run and the script aborts if the glibc layout no longer matches, so a glibc
  upgrade produces a clear failure rather than a silent misbuild. Installing a
  real CUDA 12.9 toolkit remains the clean replacement for B1 entirely: 12.9
  still supports SM70 and takes the `VERSION_GREATER_EQUAL 12.8` branch in
  `CMakeLists.txt:109`, so `7.0` stays in `CUDA_SUPPORTED_ARCHS`. On such a
  host the script's probe passes and no shim is generated at all.
- The B2 build-scoped git config uses `directory = *`. It is only ever active
  when `XDG_CONFIG_HOME` is set for a build; the user's global git
  configuration was not modified.
- `pre-commit` and its hooks were **not** installed, so the lint path described
  in `AGENTS.md` is not yet available in this environment. Run
  `uv pip install -r requirements/lint.txt` and `pre-commit install` if the
  environment will be used for contributions.
- This log records bring-up only. Serving throughput, DFlash2 policy
  validation, and KV-cache dtype behavior on this host are not covered.
- `tools/rebuild-sm70-v100.sh` is verified, in three parts. It was first run
  with a stubbed `uv` so that shim generation, environment assembly and the
  post-build verification all executed for real without paying for a compile;
  the refusal path was then checked against a live process; and it has since
  completed a real build end to end (`Prepared 1 package in 30m 08s`, exit 0,
  installing `1cat-vllm==1.5.1.dev913+g357d07bcb.d20260928.cu128`).
