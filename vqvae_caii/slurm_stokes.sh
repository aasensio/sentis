#!/bin/bash
#############################
#SBATCH -J vqvae
#SBATCH --nodes=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=4
#SBATCH -t 10:00:00
#SBATCH --mem-per-cpu=16G
#SBATCH --gres=gpu
#SBATCH --output=output_stokes.out
#############################

srun python train_stokes.py
