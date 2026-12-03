#!/bin/bash
#SBATCH --job-name=yolo11n_hpc
#SBATCH --output=slurm_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

echo "Starting Slurm HPC Benchmark Job..."
rm -f results.csv

# 1. CPU Baseline (1 Stream)
mpirun -np 1 python hpc_pipeline.py --device cpu --streams 1 --frames 150 --omp-threads 4 --batch-size 1

# 2. GPU Accelerated Scaling (1, 2, and 4 Streams across 2 MPI Ranks)
mpirun -np 1 python hpc_pipeline.py --device cuda --streams 1 --frames 300 --omp-threads 4 --batch-size 1
mpirun -np 2 python hpc_pipeline.py --device cuda --streams 2 --frames 300 --omp-threads 4 --batch-size 2
mpirun -np 2 python hpc_pipeline.py --device cuda --streams 4 --frames 300 --omp-threads 4 --batch-size 4

echo "All runs complete! Results saved to results.csv"
