#!/bin/bash
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
if (( $# == 0 )); then
    exec python3 -c 'import subprocess,sys,tempfile
with tempfile.TemporaryDirectory(prefix="papyrus-reference-") as d:
    subprocess.run(["bash",sys.argv[1],d],check=True)' "$source_dir/prepare-native.sh"
fi
scratch=$1
cd "$scratch"
requested=(libceres-dev libopencv-core-dev libopencv-imgproc-dev)
apt-get -s --no-install-recommends install "${requested[@]}" > packages.txt
mapfile -t deps < <(awk '$1=="Inst" {print $2}' packages.txt)
if (( ${#deps[@]} )); then
    apt-get download "${deps[@]}" >download.log
fi
isolated="$scratch/deps"
mkdir -p "$isolated"
shopt -s nullglob
for deb in *.deb; do dpkg-deb -x "$deb" "$isolated"; done
libs="$isolated/usr/lib/x86_64-linux-gnu"
# Debian's BLAS/LAPACK alternative symlinks are normally installed by postinst.
export LD_LIBRARY_PATH="$libs:$libs/blas:$libs/lapack:$libs/openblas-pthread"
g++ -w -std=c++20 -O2 -I"$source_dir/include" -I"$isolated/usr/include" \
    -I"$isolated/usr/include/opencv4" -I/usr/include/opencv4 -I/usr/include/eigen3 \
    "$source_dir/native_driver.cpp" "$source_dir/InpaintSurface.upstream.cpp" \
    -L"$libs" -Wl,-rpath-link,"$libs" -Wl,-rpath-link,"$libs/blas" -Wl,-rpath-link,"$libs/lapack" \
    -lceres -lopencv_imgproc -lopencv_core -lglog -o run
./run < "$source_dir/native-input.txt" > "$source_dir/native-output.txt"
printf 'Reference completed in %s\n' "$scratch"
