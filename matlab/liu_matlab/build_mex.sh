#!/bin/bash
# Compile Liu's FROST-generated dynamics (Utils/Dynamics/*.cc) and the 4 spotless (msspoly) helpers into MEX files
# for this machine -> liu_matlab/mex/. Calls clang++/g++ directly against MATLAB's headers and libraries, so it works
# even when MATLAB's own `mex` has no configured compiler (on macOS it refuses until the Xcode license is accepted).
# Liu ships Linux (.mexa64) dynamics binaries only; on Linux this step is optional. On Windows use build_mex.m.
# Env: MATLAB_ROOT (default: /Applications/MATLAB_R2026a.app on macOS, else derived from `which matlab`),
#      TA_REPO (default: ../../third_party/TA_GaitDesign).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="${TA_REPO:-$HERE/../../third_party/TA_GaitDesign}"
SRC="$REPO/Utils/Dynamics"; SPOT="$REPO/Utils/spotless/mex"
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) ARCH=maca64; EXT=mexmaca64; CXX=clang++; CC=clang ;;
  Darwin-*)     ARCH=maci64; EXT=mexmaci64; CXX=clang++; CC=clang ;;
  Linux-*)      ARCH=glnxa64; EXT=mexa64;   CXX=g++;     CC=gcc ;;
  *) echo "unsupported platform; use build_mex.m inside MATLAB"; exit 1 ;;
esac
if [ -z "$MATLAB_ROOT" ]; then
  if [ "$(uname -s)" = Darwin ] && [ -d /Applications/MATLAB_R2026a.app ]; then MATLAB_ROOT=/Applications/MATLAB_R2026a.app
  else MATLAB_ROOT="$(cd "$(dirname "$(readlink -f "$(which matlab)")")/.." && pwd)"; fi
fi
ML="$MATLAB_ROOT"; OUT="$HERE/mex"; mkdir -p "$OUT"
MX=(-O2 -fPIC -shared -w -DMATLAB_MEX_FILE -DMATLAB_DEFAULT_RELEASE=R2017b -I"$ML/extern/include"
    -L"$ML/bin/$ARCH" -lmx -lmex -Wl,-rpath,"$ML/bin/$ARCH")
n=0
for cc in "$SRC"/*.cc; do
  name="$(basename "$cc" .cc)"
  $CXX -std=c++17 -I"$SRC" "$cc" "${MX[@]}" -o "$OUT/$name.$EXT" &
  n=$((n+1)); if (( n % 8 == 0 )); then wait; fi
done
wait
# spotless helpers (same commands as Utils/spotless/spot_install.m)
$CC "$SPOT/spot_gset.c" "${MX[@]}" -o "$OUT/spot_gset.$EXT"
$CXX -std=c++17 "$SPOT/spot_mex_msspoly_check_canonical.cpp" "${MX[@]}" -o "$OUT/spot_mex_msspoly_check_canonical.$EXT"
for f in combine_powers combine_coeffs; do
  $CXX -std=c++17 "$SPOT/spot_mex_msspoly_make_canonical_$f.cpp" "$SPOT/spot_mex_helpers.cpp" "${MX[@]}" \
    -o "$OUT/spot_mex_msspoly_make_canonical_$f.$EXT"
done
echo "built $(ls "$OUT"/*."$EXT" | wc -l | tr -d ' ') MEX files ($EXT) in $OUT"
