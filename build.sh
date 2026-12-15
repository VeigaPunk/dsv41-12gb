#!/usr/bin/env bash
# Build llama.cpp b13299 from source with the options the upstream release
# workflow uses for the Linux CUDA artifact (.github/workflows/release.yml,
# job ubuntu-cuda). The source is cloned from github.com/ggml-org/llama.cpp at
# tag b13299 into engine/src on first use.
#
# Usage: build.sh NAME [PATCH...]
#   NAME    build name; a pristine worktree and out/NAME/{build,bin} are made
#   PATCH   git-apply-able patch files, applied in order
#
# Environment:
#   JOBS        build parallelism (default 16)
#   CPUSET      optional CPU list passed to `taskset -c` (e.g. 8-15)
#   CUDA_ARCH   optional CMAKE_CUDA_ARCHITECTURES override (e.g. 120a-real);
#               unset reproduces the release default architecture set
#
#   CUDA_ROOT   CUDA toolkit root holding bin/nvcc (default /opt/cuda)
#
# Everything this script writes lives under engine/ next to this script.
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
usage: build.sh NAME [PATCH...]
  NAME    build name; a pristine worktree and out/NAME/{build,bin} are made
  PATCH   git-apply-able patch files, applied in order

Environment:
  JOBS        build parallelism (default 16)
  CPUSET      optional CPU list passed to taskset -c (e.g. 8-15)
  CUDA_ARCH   optional CMAKE_CUDA_ARCHITECTURES override (e.g. 120a-real);
              unset reproduces the release default architecture set
  CUDA_ROOT   CUDA toolkit root holding bin/nvcc (default /opt/cuda)
EOF
  exit 2
}

die() {
  printf 'build.sh: error: %s\n' "$*" >&2
  exit 1
}

[[ $# -ge 1 ]] || usage
NAME="$1"
shift
[[ "$NAME" =~ ^[A-Za-z0-9._-]+$ ]] || die "invalid NAME '$NAME'"

JOBS="${JOBS:-16}"
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || die "JOBS must be a positive integer, got '$JOBS'"
CPUSET="${CPUSET:-}"
CUDA_ARCH="${CUDA_ARCH:-}"
CUDA_ROOT="${CUDA_ROOT:-/opt/cuda}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
SRC="$ROOT/engine/src"
WORK="$ROOT/engine/work/$NAME"
BUILD="$ROOT/engine/out/$NAME/build"
BIN="$ROOT/engine/out/$NAME/bin"
EXPECTED_COMMIT=db5c8a04f6c143eab10a606a52c8ed47a45b74de


PATCHES=()
for p in "$@"; do
  [[ -f "$p" ]] || die "patch not found: $p"
  PATCHES+=("$(realpath -e -- "$p")")
done

for tool in git cmake ninja sha256sum realpath; do
  command -v "$tool" >/dev/null 2>&1 || die "$tool not found in PATH"
done
if [[ ! -f "$SRC/CMakeLists.txt" ]]; then
  printf '==> cloning llama.cpp b13299 into %s\n' "$SRC"
  mkdir -p "$ROOT/engine"
  git clone --quiet --depth 1 --branch b13299 https://github.com/ggml-org/llama.cpp "$SRC"
fi
if [[ -n "$CPUSET" ]]; then
  command -v taskset >/dev/null 2>&1 || die "CPUSET set but taskset not found in PATH"
fi
[[ -x $CUDA_ROOT/bin/nvcc ]] || die "$CUDA_ROOT/bin/nvcc not found (set CUDA_ROOT)"
export PATH="$CUDA_ROOT/bin:$PATH"
export NVCC_CCBIN="${NVCC_CCBIN:-/usr/bin/g++}"

lowprio() {
  if [[ -n "$CPUSET" ]]; then
    taskset -c "$CPUSET" nice -n 19 "$@"
  else
    nice -n 19 "$@"
  fi
}

# ---- pristine worktree at the release tag -------------------------------
if [[ -e "$WORK" ]] || git -C "$SRC" worktree list --porcelain | grep -Fqx "worktree $WORK"; then
  git -C "$SRC" worktree remove --force "$WORK" >/dev/null 2>&1 || rm -rf "$WORK"
fi
git -C "$SRC" worktree prune
rm -rf "$WORK"
mkdir -p "$ROOT/engine/work"
printf '==> worktree %s at b13299\n' "$WORK"
git -C "$SRC" worktree add --detach --force "$WORK" b13299
head_commit="$(git -C "$WORK" rev-parse HEAD)"
[[ "$head_commit" == "$EXPECTED_COMMIT" ]] ||
  die "worktree HEAD is $head_commit, expected $EXPECTED_COMMIT"

# ---- patches, in order, fail on the first one that does not apply --------
for p in "${PATCHES[@]}"; do
  printf '==> applying %s\n' "$p"
  git -C "$WORK" apply --verbose --whitespace=nowarn "$p" ||
    die "git apply failed for $p"
done

# ---- configure -----------------------------------------------------------
rm -rf "$BUILD" "$BIN"
cmake_args=(
  -S "$WORK" -B "$BUILD" -G Ninja
  -DCUDAToolkit_ROOT=$CUDA_ROOT
  -DCMAKE_CUDA_COMPILER=$CUDA_ROOT/bin/nvcc
  -DCMAKE_BUILD_TYPE=Release
  "-DCMAKE_INSTALL_RPATH=\$ORIGIN"
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
  -DGGML_BACKEND_DL=ON
  -DGGML_NATIVE=OFF
  -DGGML_CPU_ALL_VARIANTS=ON
  -DGGML_CUDA=ON
  -DGGML_CUDA_NCCL=OFF
  -DLLAMA_BUILD_EXAMPLES=OFF
  -DLLAMA_BUILD_TESTS=OFF
  -DLLAMA_BUILD_TOOLS=ON
  -DLLAMA_BUILD_SERVER=ON
  -DGGML_RPC=ON
  -DLLAMA_CONNECT=OFF
)
[[ -z "$CUDA_ARCH" ]] || cmake_args+=("-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH")
printf '==> configure %s\n' "$BUILD"
lowprio cmake "${cmake_args[@]}"

# ---- build --------------------------------------------------------------
printf '==> build with -j %s%s\n' "$JOBS" "${CPUSET:+ on CPUs $CPUSET}"
lowprio cmake --build "$BUILD" -j "$JOBS"
[[ -x "$BUILD/bin/llama-server" ]] || die "build finished without $BUILD/bin/llama-server"

# ---- publish binaries ---------------------------------------------------
rm -rf "$BIN"
mkdir -p "$BIN"
cp -a "$BUILD/bin/." "$BIN/"
printf '==> binaries in %s\n' "$BIN"
"$BIN/llama-server" --version
printf '==> sha256(llama-server)\n'
sha256sum -- "$BIN/llama-server"
