#!/usr/bin/env bash

if ! command -v hipify-perl > /dev/null 2>&1; then
  echo "Error: hipify-perl not found in PATH" >&2
  exit 1
fi

for f in compressor-standalone.cu decompressor-standalone.cu; do
  if [[ ! -f "$f" ]]; then
    echo "Error: '$f' not found in $(pwd)" >&2
    echo "Run the following to generate the standalone codes for GPU:" >&2
    echo "./generate_standalone_GPU_compressor_decompressor.py" >&2
    exit 1
  fi
done

./hipify/dehipify.sh

hipify-perl -inplace include/*.h
hipify-perl -inplace preprocessors/d_*.h
hipify-perl -inplace components/include/d_*.h
hipify-perl -inplace components/d_*.h
hipify-perl -inplace verifiers/d_*.h
hipify-perl -inplace compressor-standalone.cu
hipify-perl -inplace decompressor-standalone.cu

printf "\nFor NVIDIA GPUs, compile with\n"
printf "hipcc -O3 -arch=sm_70 -fmad=false -DUSE_GPU -diag-suppress 2810 -Xcompiler \"-O3 -march=native -fopenmp -mno-fma -ffp-contract=off -Wno-unused-result\" -I. -std=c++17 -o compress compressor-standalone.cu\n"
printf "hipcc -O3 -arch=sm_70 -fmad=false -DUSE_GPU -diag-suppress 2810 -Xcompiler \"-O3 -march=native -fopenmp -mno-fma -ffp-contract=off -Wno-unused-result\" -I. -std=c++17 -o decompress decompressor-standalone.cu\n"

printf "\nFor AMD GPUs, compile with\n"
printf "hipcc -O3 --offload-arch=native -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o compress compressor-standalone.cu\n"
printf "hipcc -O3 --offload-arch=native -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o decompress decompressor-standalone.cu\n"

printf "\nOn AMD, Use --offload-arch=<arch> to explicitly specify the target architecture (https://llvm.org/docs/AMDGPUUsage.html#processors) (e.g., --offload-arch=gfx1100)\n"

printf "\nRun encoder with:\n./compress input_file_name compressed_file_name [y]\n"
printf "Run decoder with:\n./decompress compressed_file_name decompressed_file_name [y]\n"
