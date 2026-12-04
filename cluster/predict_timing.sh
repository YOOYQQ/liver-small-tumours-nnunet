#!/bin/bash
# Inference time on the fold 0 validation cases, one configuration after the other on GPU 0.
cd /workspace/pilot
mkdir -p val_images
python - <<'PY'
import json, os, shutil
pre = os.environ['nnUNet_preprocessed']; raw = os.environ['nnUNet_raw']
val = json.load(open(f'{pre}/Dataset003_Liver/splits_final.json'))[0]['val']
for c in val:
    shutil.copy(f'{raw}/Dataset003_Liver/imagesTr/{c}_0000.nii.gz', 'val_images/')
print(len(val), 'cases copied')
PY
for cfg in 3d_lowres 3d_fullres; do
  start=$(date +%s)
  CUDA_VISIBLE_DEVICES=0 nnUNetv2_predict -i val_images -o pred_$cfg -d 3 -c $cfg -f 0 -tr nnUNetTrainer_250epochs
  end=$(date +%s)
  echo "$cfg $((end-start)) s, $(ls val_images | wc -l) cases" >> predict_time.txt
done
cat predict_time.txt
