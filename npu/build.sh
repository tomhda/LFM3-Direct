# Usage: bash npu/build.sh [lfm3|prompt]
set -eu
cd "$(dirname "$0")"
dest=$HOME/d1fast-aie-578bf8ecdf2b1be0/rootfs/workspace/lfm3q4
mkdir -p "$dest" ../build
cp *.cc *.h *.py compile.sh "$dest/"
bash ../boxAie.sh bash lfm3q4/compile.sh "${1:-all}"
cp "$dest"/*.xclbin "$dest"/*.bin ../build/
