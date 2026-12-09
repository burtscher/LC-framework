#!/usr/bin/env bash

if ! command -v hipify-perl > /dev/null 2>&1; then
  echo "Error: hipify-perl not found in PATH" >&2
  exit 1
fi

for f in lc.h lc.cu; do
  if [[ ! -f "$f" ]]; then
    echo "Error: '$f' not found in $(pwd)" >&2
    echo "Run the following to generate the framework for GPU:" >&2
    echo "./generate_Device_LC-Framework.py" >&2
    exit 1
  fi
done

./hipify/dehipify.sh

hipify-perl -inplace include/*.h
hipify-perl -inplace preprocessors/d_*.h
hipify-perl -inplace components/include/d_*.h
hipify-perl -inplace components/d_*.h
hipify-perl -inplace verifiers/d_*.h
hipify-perl -inplace lc.h
hipify-perl -inplace lc.cu

printf "\n----- Device Mode -----\n"
printf "For NVIDIA GPUs, compile with\nhipcc -O3 -arch=sm_70 -fmad=false -DUSE_GPU -diag-suppress 2810 -Xcompiler \"-O3 -march=native -fopenmp -mno-fma -ffp-contract=off -Wno-unused-result\" -I. -std=c++17 -o lc lc.cu\n"
printf "\nFor AMD GPUs, compile with\nhipcc -O3 --offload-arch=native -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o lc lc.cu\n"

printf "\n----- Hybrid Mode (only recommended for testing) -----\n"
printf "For NVIDIA GPUs, compile with\nhipcc -O3 -arch=sm_70 -fmad=false -DUSE_CPU -DUSE_GPU -diag-suppress 2810 -Xcompiler \"-O3 -march=native -fopenmp -mno-fma -ffp-contract=off -Wno-unused-result\" -I. -std=c++17 -o lc lc.cu\n"
printf "\nFor AMD GPUs, compile with\nhipcc -O3 --offload-arch=native -DUSE_CPU -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o lc lc.cu\n"

printf "\nOn AMD, Use --offload-arch=<arch> to explicitly specify the target architecture (https://llvm.org/docs/AMDGPUUsage.html#processors) (e.g., --offload-arch=gfx1100)\n"

printf "\nRun the following command to see the usage message\n./lc\n"
