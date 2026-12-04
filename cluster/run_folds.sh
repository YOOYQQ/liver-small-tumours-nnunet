#!/bin/bash
# Folds 1-4: starts after fold 0 has finished.
cd /workspace/pilot
while pgrep -f "nnUNetv2_train 3" > /dev/null; do sleep 60; done
for f in 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=0 nnUNet_n_proc_DA=24 nnUNetv2_train 3 3d_lowres $f -tr nnUNetTrainer_250epochs > log_3d_lowres_f$f.txt 2>&1 &
  P1=$!
  CUDA_VISIBLE_DEVICES=1 nnUNet_n_proc_DA=24 nnUNetv2_train 3 3d_fullres $f -tr nnUNetTrainer_250epochs > log_3d_fullres_f$f.txt 2>&1 &
  P2=$!
  wait $P1 $P2
  echo "fold $f done $(date)"
done
echo "ALL FOLDS DONE"
