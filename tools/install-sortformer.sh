#!/bin/sh
set -eu

package=$(CDPATH='' cd -- "$(dirname -- "$0")/sortformer" && pwd)
runtime="$HOME/Library/Application Support/Language Converter/tools/sortformer"
bundle="SortformerOffline_v2.1.mlmodelc"
revision=ae9a27ab45dc0aa3abede7d2d6bad2b7a69aa6d1
source="https://huggingface.co/FluidInference/diar-streaming-sortformer-coreml/resolve/$revision/v3/fp16/$bundle"
mkdir -p "$runtime"
stage=$(mktemp -d "$runtime/.install.XXXXXX")
trap 'rm -rf "$stage"' EXIT
trap 'exit 1' HUP INT TERM

if [ ! -d "$runtime/$bundle" ]; then
    mkdir -p "$stage/$bundle/weights" "$stage/$bundle/analytics"
    for file in model.mil coremldata.bin weights/weight.bin analytics/coremldata.bin; do
        curl --fail --location --silent --show-error --retry 2 "$source/$file" -o "$stage/$bundle/$file"
    done
    mv -n "$stage/$bundle" "$runtime/"
fi

swift build --package-path "$package" --scratch-path "$runtime/build" -c release --product sortformer
install -m 755 "$runtime/build/release/sortformer" "$stage/sortformer"
mv -f "$stage/sortformer" "$runtime/sortformer"
printf 'Installed NVIDIA Sortformer v2.1 in %s\n' "$runtime"
