#!/usr/bin/env bash
# Build only the native helpers for this source profile.
set -euo pipefail
out=${1:?Pass a new output directory}
mkdir -- "$out"
out=$(cd -- "$out" && pwd -P)
cd "$(dirname "$0")"
sha256sum -c kernels.sha256
compiler="${XTDK_ROOT:-/xtdk}/bin/clang++"
runtime=${XPU_ROOT:-/usr/local/xpu}
"$compiler" --version
build() {
    local source=$1 name=$2
    local flags=(-x xpu --target=x86_64-linux-gnu --xpu-arch=xpu3 -std=c++17
                 -O2 -ffp-contract=off -fno-fast-math "-I$runtime/include" -fPIC)
    if [[ $source == residual.xpu ]]; then
        "$compiler" "${flags[@]}" -S -emit-llvm --offload-device-only "$source" -o "$out/residual.ll"
        grep -q "xpu_kernel void" "$out/residual.ll"
        grep -q "llvm.xpu.lm2gm" "$out/residual.ll"
        if grep -Eq 'fmuladd|fma[.]' "$out/residual.ll"; then
            echo "Unexpected fused arithmetic" >&2
            exit 1
        fi
    fi
    "$compiler" "${flags[@]}" -shared "$source" "-L$runtime/so" \
        -lxpurt -lpthread -ldl -lm -o "$out/$name.so"
    nm -D "$out/$name.so" | grep " T $name$"
    if [[ $name == night_sink ]]; then
        nm -D "$out/$name.so" | grep ' T night_batch$'
    fi
    (cd "$out" && sha256sum "$name.so" >> libraries.sha256)
}

build sink_batch.xpu night_sink
build residual.xpu night_residual
