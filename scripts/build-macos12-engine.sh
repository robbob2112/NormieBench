#!/bin/sh
set -eu

LLAMA_COMMIT=e9fa0781f1c25fc4fe8c86be1edc6970661ad6f0
LLAMA_TAG=b10173
BACKEND=${1:-metal}
case "$BACKEND" in
    metal)
        ENGINE_NAME=normiebench-llama-$LLAMA_TAG-macos12-x64-r1
        BACKEND_FLAGS="-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_VULKAN=OFF"
        ;;
    vulkan)
        ENGINE_NAME=normiebench-llama-$LLAMA_TAG-macos12-x64-vulkan-r1
        BACKEND_FLAGS="-DGGML_METAL=OFF -DGGML_VULKAN=ON"
        : "${VULKAN_SDK:?Set VULKAN_SDK to the pinned macOS Vulkan SDK root}"
        grep -Eq '^#define VK_HEADER_VERSION 341$' \
            "$VULKAN_SDK/include/vulkan/vulkan_core.h" || {
            echo "Vulkan SDK 1.4.341.x is required" >&2
            exit 1
        }
        VULKAN_SDK_LICENSE=$(dirname "$VULKAN_SDK")/Licenses/LICENSE.txt
        test -f "$VULKAN_SDK_LICENSE" || {
            echo "Vulkan SDK license notices were not found" >&2
            exit 1
        }
        ;;
    *)
        echo "usage: $0 [metal|vulkan] [output-directory]" >&2
        exit 2
        ;;
esac
SOURCE_DATE_EPOCH=1577836800
export SOURCE_DATE_EPOCH
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
OUTPUT_DIR=${2:-"$PROJECT_DIR/release-assets/engines"}
WORK_DIR=$(mktemp -d "${TMPDIR:-/tmp}/normiebench-engine.XXXXXX")

cleanup() {
    rm -rf "$WORK_DIR"
}
trap cleanup EXIT INT TERM

command -v cmake >/dev/null 2>&1 || {
    echo "cmake is required" >&2
    exit 1
}

git clone --quiet --filter=blob:none https://github.com/ggml-org/llama.cpp.git "$WORK_DIR/llama.cpp"
git -C "$WORK_DIR/llama.cpp" checkout --quiet "$LLAMA_COMMIT"
git -C "$WORK_DIR/llama.cpp" apply \
    "$SCRIPT_DIR/patches/llama-b10173-macos12-accelerate.patch"

cmake -S "$WORK_DIR/llama.cpp" -B "$WORK_DIR/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_BUILD_RPATH=@loader_path \
    -DCMAKE_INSTALL_RPATH=@loader_path \
    -DCMAKE_OSX_ARCHITECTURES=x86_64 \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=12.0 \
    -DBUILD_SHARED_LIBS=ON \
    -DGGML_ACCELERATE=ON \
    -DGGML_BACKEND_DL=ON \
    -DGGML_BLAS=ON \
    -DGGML_BLAS_VENDOR=Apple \
    -DGGML_CPU_ALL_VARIANTS=ON \
    -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF \
    -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_OPENSSL=OFF \
    $BACKEND_FLAGS
cmake --build "$WORK_DIR/build" --config Release --target llama-bench --parallel

PACKAGE_DIR="$WORK_DIR/$ENGINE_NAME"
mkdir -p "$PACKAGE_DIR" "$OUTPUT_DIR"
find "$WORK_DIR/build" \
    \( -type f -o -type l \) \
    \( -path "*/bin/llama-bench" -o -name "*.dylib" -o -name "*.so" \) \
    -exec cp -L {} "$PACKAGE_DIR/" \;
cp "$WORK_DIR/llama.cpp/LICENSE" "$PACKAGE_DIR/"
if [ "$BACKEND" = "vulkan" ]; then
    cp -L "$VULKAN_SDK/lib/libvulkan.1.dylib" "$PACKAGE_DIR/libvulkan.1.dylib"
    cp -L "$VULKAN_SDK/lib/libMoltenVK.dylib" "$PACKAGE_DIR/libMoltenVK.dylib"
    cp "$VULKAN_SDK_LICENSE" "$PACKAGE_DIR/VULKAN-SDK-LICENSES.txt"
    printf '%s\n' \
        '{' \
        '  "file_format_version": "1.0.0",' \
        '  "ICD": {' \
        '    "library_path": "./libMoltenVK.dylib",' \
        '    "api_version": "1.4.0",' \
        '    "is_portability_driver": true' \
        '  }' \
        '}' > "$PACKAGE_DIR/MoltenVK_icd.json"
fi
find "$PACKAGE_DIR" -type f \
    \( -name "llama-bench" -o -name "*.dylib" -o -name "*.so" \) \
    ! -name "libMoltenVK.dylib" ! -name "libvulkan.1.dylib" \
    -exec strip -x {} \;

ARCHIVE="$OUTPUT_DIR/$ENGINE_NAME.tar.gz"
find "$PACKAGE_DIR" -type f -exec touch -t 202001010000 {} \;
(
    cd "$WORK_DIR"
    find "$ENGINE_NAME" -type f |
        LC_ALL=C sort |
        COPYFILE_DISABLE=1 tar -cf - -T - |
        gzip -n > "$ARCHIVE"
)
(
    cd "$OUTPUT_DIR"
    shasum -a 256 "$(basename "$ARCHIVE")" > "$(basename "$ARCHIVE").sha256"
)

echo "Built $ARCHIVE"
otool -L "$PACKAGE_DIR/llama-bench"
otool -l "$PACKAGE_DIR/llama-bench" |
    awk '/LC_BUILD_VERSION/{found=1} found && /minos/{print "Minimum macOS: " $2; exit}'
