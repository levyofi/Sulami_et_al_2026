#!/bin/bash
echo "Starting model training..."
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=disabled /home/ofir/miniconda3/envs/microclimate_gpu/bin/python code/model_trainer.py --size 31 --batch_size 32 > training_log.txt 2>&1
echo "Training finished. Starting evaluation..."
CUDA_VISIBLE_DEVICES=1 /home/ofir/miniconda3/envs/microclimate_gpu/bin/python code/MicroclimateModelAnalysis.py --size 31 --batch_size 32 > evaluation_log.txt 2>&1
echo "Evaluation finished."
