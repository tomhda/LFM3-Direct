set -eu
dest=$HOME/d1fast-aie-578bf8ecdf2b1be0/rootfs/workspace/lfm3direct
mkdir -p "$dest"
cp compile.sh graph.py dot.cc "$dest/"
bash boxAie.sh bash lfm3direct/compile.sh
cp "$dest"/{dot.xclbin,inst.bin} .
