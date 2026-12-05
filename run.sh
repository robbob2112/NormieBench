#!/usr/bin/env bash
# Default: curl -fsSL https://normiebench.com/run.sh | bash
# CPU:     curl -fsSL https://normiebench.com/run.sh | NORMIEBENCH_DEVICE=cpu bash
# GPU:     curl -fsSL https://normiebench.com/run.sh | NORMIEBENCH_DEVICE=gpu bash
# GPU 2:   curl -fsSL https://normiebench.com/run.sh | NORMIEBENCH_GPU_INDEX=1 bash
# Single:  curl -fsSL https://normiebench.com/run.sh | NORMIEBENCH_SINGLE_GPU=1 bash
# Backend: curl -fsSL https://normiebench.com/run.sh | NORMIEBENCH_BACKEND=vulkan bash
#          (auto|cpu|cuda|rocm|sycl|vulkan|metal - auto is the default and
#           is what the leaderboard expects; naming one does not fall back)

set -euo pipefail

command -v curl >/dev/null 2>&1 || {
  echo "normiebench: curl is required to download the verified runner" >&2
  exit 1
}

version="7.0.0-alpha.1"

# checks before the first download take a moment and a silent terminal
# looks hung
printf '
'
printf '                   _     _               _
'
printf ' ___ ___ ___ _____|_|___| |_ ___ ___ ___| |_
'
printf '|   | . |  _|     | | -_| . | -_|   |  _|   |
'
printf '|_|_|___|_| |_|_|_|_|___|___|___|_|_|___|_|_|
'
printf '
  the one-command local LLM benchmark for normal hardware
'
printf '  bootstrap %s - normiebench.com

' "$version"
os="$(uname -s)"
architecture="$(uname -m)"

case "$os" in
  Linux) platform="linux" ;;
  Darwin) platform="macos" ;;
  *) echo "normiebench: unsupported operating system: $os" >&2; exit 1 ;;
esac

case "$architecture" in
  x86_64|amd64) architecture="x86_64" ;;
  arm64|aarch64) architecture="aarch64" ;;
  *) echo "normiebench: $architecture is unsupported; a 64-bit OS is required" >&2; exit 1 ;;
esac

artifact="normiebench-${platform}-${architecture}"
base_url="https://normiebench.com/downloads/${version}"
if [[ -n "${XDG_CACHE_HOME:-}" ]]; then
  cache_root="${XDG_CACHE_HOME}/normiebench"
elif [[ -n "${HOME:-}" && "$platform" == "macos" ]]; then
  cache_root="${HOME}/Library/Caches/normiebench"
elif [[ -n "${HOME:-}" ]]; then
  cache_root="${HOME}/.cache/normiebench"
else
  echo "normiebench: HOME or XDG_CACHE_HOME is required for a per-user install" >&2
  exit 1
fi
install_directory="${cache_root}/bin"
executable="${install_directory}/${artifact}"
checksum_file="${executable}.sha256"
temporary="${executable}.download"
mkdir -p "$install_directory"

expected=""
for attempt in 1 2 3 4 5; do
  if curl -fsSL "${base_url}/${artifact}.sha256" -o "$checksum_file"; then
    candidate="$(awk '{print $1}' "$checksum_file")"
    if [[ "$candidate" =~ ^[a-fA-F0-9]{64}$ ]]; then
      expected="$candidate"
      break
    fi
  fi
  [[ "$attempt" == "5" ]] || sleep "$((1 << (attempt - 1 < 3 ? attempt - 1 : 3)))"
done
[[ -n "$expected" ]] || {
  echo "normiebench: checksum unavailable or invalid after 5 attempts" >&2
  exit 1
}

checksum() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    echo "normiebench: sha256sum or shasum is required to verify the runner" >&2
    exit 1
  fi
}

if [[ ! -f "$executable" ]] || [[ "$(checksum "$executable")" != "$expected" ]]; then
  echo "Downloading normiebench ${version}..."
  verified="false"
  for attempt in 1 2 3 4 5; do
    if curl -fL --progress-bar "${base_url}/${artifact}" -o "$temporary"; then
      actual="$(checksum "$temporary")"
      if [[ "$actual" == "$expected" ]]; then
        verified="true"
        break
      fi
    fi
    rm -f "$temporary"
    [[ "$attempt" == "5" ]] || sleep "$((1 << (attempt - 1 < 3 ? attempt - 1 : 3)))"
  done
  [[ "$verified" == "true" ]] || {
    echo "normiebench: download unavailable or checksum mismatch after 5 attempts" >&2
    exit 1
  }
  mv "$temporary" "$executable"
fi
# Applied unconditionally: a cached binary that already matches the checksum can
# still have lost its executable bit, and the download branch is skipped in
# exactly that case.
chmod +x "$executable"

device="${NORMIEBENCH_DEVICE:-auto}"
case "$device" in auto|cpu|gpu) ;; *) device="auto" ;; esac

arguments=(--device "$device")
backend="${NORMIEBENCH_BACKEND:-}"
case "$backend" in
  auto|cpu|cuda|rocm|sycl|vulkan|metal) arguments+=(--backend "$backend") ;;
  "") ;;
  *) printf "normiebench: unknown backend %s
" "$backend" >&2; exit 1 ;;
esac
gpu_index="${NORMIEBENCH_GPU_INDEX:-}"
[[ "$gpu_index" =~ ^[0-9]+$ ]] && arguments+=(--gpu-index "$gpu_index")
[[ "${NORMIEBENCH_SINGLE_GPU:-0}" == "1" ]] && arguments+=(--single-gpu)
[[ "${NORMIEBENCH_NO_SUBMIT:-0}" == "1" ]] && arguments+=(--no-submit)
exec "$executable" "${arguments[@]}"
