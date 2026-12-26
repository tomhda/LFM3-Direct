set -eu
cd /workspace/lfm3direct
python3 graph.py > design.mlir
/opt/peano/llvm-aie/bin/clang++ -O2 -std=c++20 --target=aie2p-none-unknown-elf -DNDEBUG -I/opt/mlir-aie/install/include -c dot.cc -o dot.o
aiecc.py --aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge --aie-generate-xclbin --xclbin-name=dot.xclbin --aie-generate-npu-insts --npu-insts-name=inst.bin design.mlir
