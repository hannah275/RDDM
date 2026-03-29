#!/bin/bash
#
#SBATCH --job-name=example-gpu    # Job name for tracking
#SBATCH --partition=gecko  # Partition you wish to use (see above for list)
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24        # Number of CPU threads used by your job
#SBATCH --gres=gpu:1              # Number of GPUs to use 
#SBATCH --time=2-00:00:00         # Job time limit set to 2 days (48 hours)
#
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_80 # Events to send email on, remove if you don't want this
#SBATCH --output=joboutput_%j.out # Standard out from your job
#SBATCH --error=joboutput_%j.err  # Standard error from your job

## Initialisation ##
source /etc/profile.d/modules.sh
source /etc/profile.d/conda.sh
##nvidia-smi##
## Execute your program(s) ##
conda activate virtualenvironmentconda
module load CUDA
#sets how the intel MKL handles threading
export MKL_THREADING_LAYER=GNU

nvidia-smi 

#tells the system where to look for the file
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cu13/lib:$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
##python train.py##
python std_eval.py
