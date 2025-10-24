#!/bin/bash
#SBATCH --job-name=main_job
#SBATCH --output=result.txt
#SBATCH --time=23:00:00
#SBATCH --mem=5G
#SBATCH --output=mainoutput.%j.test.out

export SLURM_EXPORT_ENV=ALL
module load Anaconda3/2022.05
source activate crowd

srun python ./slurm_handler_configs.py