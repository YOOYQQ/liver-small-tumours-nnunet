#!/bin/bash
# Fold 0: both configurations in parallel, one per GPU, with a VRAM log.
cd /workspace/pilot
nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv -l 5 > vram.csv &
LOG=$!
CUDA_VISIBLE_DEVICES=0 nnUNet_n_proc_DA=24 nnUNetv2_train 3 3d_lowres 0 -tr nnUNetTrainer_250epochs > log_3d_lowres.txt 2>&1 &
P1=$!
sleep 180   # stagger start-up so data loading does not overload the CPU
CUDA_VISIBLE_DEVICES=1 nnUNet_n_proc_DA=24 nnUNetv2_train 3 3d_fullres 0 -tr nnUNetTrainer_250epochs > log_3d_fullres.txt 2>&1 &
P2=$!
wait $P1 $P2
kill $LOG
echo "ALL DONE"
