#!/usr/bin/env bash

function resetFile {
  mv $1 $(dirname $1)/$(basename $1 .prehip)
}

function resetDir {
  files=($(ls $1/*.prehip))
  if [[ ${#files[@]} > 0 ]]; then
    for file in "${files[@]}"; do
      echo "[DE-HIPIFY] restoring $file"
      resetFile $file
    done
  fi
}

echo "[DE-HIPIFY] restoring existing .prehip files..."
resetDir include
resetDir preprocessors
resetDir components
resetDir components/include
resetDir verifiers
resetDir .
echo "[DE-HIPIFY] done."

