#!/usr/bin/env bash
#SBATCH --job-name=hw07
#SBATCH --output=hw07-%j.out
#SBATCH --error=hw07-%j.err
#SBATCH --partition=instruction
#SBATCH --time=00:30:00
#SBATCH --mem=24G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1

# Run from the folder that holds the HW07 sources:
#   cd ~/repo759/HW07 && sbatch ~/hw07.sh

module load nvidia/cuda

nvcc task1.cu matmul.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 -o task1 || exit 1
nvcc task2.cu reduce.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 -o task2 || exit 1

echo "=== sanity: task1 1025 32 (int, float, double: first, last, ms) ==="
./task1 1025 32
echo "=== sanity: task1 100 16 ==="
./task1 100 16
echo "=== sanity: task2 1000000 1024 ==="
./task2 1000000 1024
echo "=== sanity: task2 1000 1024 (single block) ==="
./task2 1000 1024

# 1(b): time vs n for all three types, block_dim = 32.
echo "n,int_ms,float_ms,double_ms" > task1_bd32.csv
for p in $(seq 5 14); do
  n=$((1 << p))
  out=$(./task1 "$n" 32)
  echo "$n,$(echo "$out" | sed -n '3p;6p;9p' | paste -sd,)" >> task1_bd32.csv
done

# 1(c): block_dim sweep at n = 2^14 (the 32 row comes from the loop above).
echo "block_dim,int_ms,float_ms,double_ms" > task1_blockdim.csv
for bd in 8 16; do
  out=$(./task1 16384 "$bd")
  echo "$bd,$(echo "$out" | sed -n '3p;6p;9p' | paste -sd,)" >> task1_blockdim.csv
done
echo "32,$(tail -n 1 task1_bd32.csv | cut -d, -f2-)" >> task1_blockdim.csv

# 2(b): time vs N for threads_per_block = 1024 and 256.
echo "N,ms_1024,ms_256" > task2_times.csv
for p in $(seq 10 30); do
  N=$((1 << p))
  t1=$(./task2 "$N" 1024 | sed -n '2p')
  t2=$(./task2 "$N" 256 | sed -n '2p')
  echo "$N,$t1,$t2" >> task2_times.csv
done

echo "=== task1_bd32.csv ==="; cat task1_bd32.csv
echo "=== task1_blockdim.csv ==="; cat task1_blockdim.csv
echo "=== task2_times.csv ==="; cat task2_times.csv
