#!/bin/bash
#############################
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=4
#SBATCH -t 24:00:00
#SBATCH --mem=16G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=output_stokes.out
#############################

srun python train_stokes.py
