#!/bin/bash
#############################
#SBATCH -J vqvqe
#SBATCH --nodes=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=4
#SBATCH -t 12:00:00
#SBATCH --mem-per-cpu=16G
#SBATCH --gres=gpu
#SBATCH --output=output_model.out
#############################

srun python train_model.py
