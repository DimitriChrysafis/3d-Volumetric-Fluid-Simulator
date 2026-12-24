set -eu
cd "$(dirname "$0")"
out=${1:-build}
mkdir -p "$out"
for f in solver surface; do xcrun metal -std=metal3.1 -O3 -c $f.metal -o "$out/$f.air"; done
xcrun metallib "$out/solver.air" "$out/surface.air" -o "$out/default.metallib"
clang++ -std=c++20 -O3 -Wall -Wextra -fobjc-arc -framework Metal -framework Foundation -lz bake.mm -o "$out/bake"
