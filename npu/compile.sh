# Runs inside the mlir-aie root filesystem.
set -eu
cd /workspace/lfm3q4
flags="-O2 -std=c++20 --target=aie2p-none-unknown-elf -DNDEBUG -Wno-unknown-attributes -Wno-macro-redefined -Wno-empty-body -Wno-deprecated-declarations -I/opt/mlir-aie/install/include"
python3 product.py product.s
for f in lfm3 prompt; do /opt/peano/llvm-aie/bin/clang++ $flags -c $f.cc -o $f.o & done
wait
ulimit -v 6000000
# The FIFO loops run a count read at run time, so they cannot be unrolled.
aie="timeout 120 aiecc.py -j 4 --dynamic-objFifos --no-compile-host --no-xchesscc --no-xbridge"
# graph, name, chunks between cores, chunks per core, results; the engine checks the same numbers.
# The first shape of a graph also builds its xclbin.
build() {
  graph=$1 name=$2 xclbin=$3
  shift 3
  # prompt_graph.py places its buffers itself.
  if [ $graph = prompt_graph ]; then alloc=--alloc-scheme=basic-sequential; else alloc=; fi
  python3 $graph.py "$@" > $name.mlir
  if [ $xclbin = - ]; then
    $aie $alloc --no-compile --no-link --aie-generate-npu-insts --npu-insts-name=$name.bin $name.mlir
  else
    $aie $alloc --aie-generate-xclbin --xclbin-name=$xclbin.xclbin --aie-generate-npu-insts --npu-insts-name=$name.bin $name.mlir
  fi
}
rm -f *.xclbin *.bin
only=${1:-all}
if [ $only != prompt ]; then
  build graph first lfm3 524 524 65 &
  build graph middle - 475 475 61 &
  build graph last - 2447 2447 304 &
  build graph last_no_head - 2447 447 54 &
fi
if [ $only != lfm3 ]; then
  build prompt_graph prompt_first prompt 1052 19 &
  build prompt_graph prompt_middle - 952 15 &
  build prompt_graph prompt_last - 502 8 &
fi
wait
ls -la *.xclbin *.bin
/opt/peano/llvm-aie/bin/llvm-size $(find . -maxdepth 2 -path "./*first.mlir.prj/*" \( -name "core_0_2.elf" -o -name "core_1_3.elf" \)) | cut -f1,6
