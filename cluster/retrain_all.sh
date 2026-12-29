#!/bin/bash
# Second run on a rented machine: trains 3d_lowres, 3d_fullres and 3d_cascade_fullres (5 folds each, 15 trainings),
# keeps the tumour probabilities for FROC, and packs everything, weights included, for download.
#
# Usage, from the repository folder, inside tmux, in this order:
#   bash cluster/retrain_all.sh check    is this machine good enough? (seconds)
#   bash cluster/retrain_all.sh setup    download, convert and preprocess the data, compare with the first run
#   bash cluster/retrain_all.sh test     one epoch plus validation, to find problems before the long run
#   bash cluster/retrain_all.sh train    all 15 trainings, one per GPU at a time
#   bash cluster/retrain_all.sh status   what is done, running or failed
#   bash cluster/retrain_all.sh pack     two .tar files to download
#
# "train" can be stopped and started again: finished folds are skipped, unfinished ones continue from the last
# checkpoint (nnU-Net saves one every 50 epochs).

cd "$(dirname "$0")/.." || exit 1
BASE=${BASE:-/workspace/nnUNet}
export nnUNet_raw=${nnUNet_raw:-$BASE/nnUNet_raw}
export nnUNet_preprocessed=${nnUNet_preprocessed:-$BASE/nnUNet_preprocessed}
export nnUNet_results=${nnUNet_results:-$BASE/nnUNet_results}
export nnUNet_def_n_proc=${nnUNet_def_n_proc:-3}     # export processes per training; saved probabilities need much RAM

DS=Dataset003_Liver
TR=nnUNetTrainer_250epochs
MODEL=$nnUNet_results/$DS/${TR}__nnUNetPlans__
SPLITS=$nnUNet_preprocessed/$DS/splits_final.json
LOGS=logs_run2                                       # logs/ holds the first run
EXPECTED=${EXPECTED:-131}
URL=https://msd-for-monai.s3-us-west-2.amazonaws.com/Task03_Liver.tar
MD5=a90ec6c4aa7f6a3d087205e23d4e6397                 # both from MONAI (monai/apps/datasets.py)

JOBS="3d_lowres:0 3d_lowres:1 3d_lowres:2 3d_lowres:3 3d_lowres:4
      3d_fullres:0 3d_fullres:1 3d_fullres:2 3d_fullres:3 3d_fullres:4
      3d_cascade_fullres:0 3d_cascade_fullres:1 3d_cascade_fullres:2 3d_cascade_fullres:3 3d_cascade_fullres:4"

mkdir -p $LOGS probs "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"
say () { echo "$(date '+%m-%d %H:%M')  $*" | tee -a $LOGS/progress.txt; }

n_gpu () { nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l; }
GPUS=${GPUS:-$(n_gpu)}

n_cpu () {      # cores this container may use: a rented container can see more cores than it gets
  local q p n; n=$(env -u OMP_NUM_THREADS nproc)
  read -r q p 2>/dev/null < /sys/fs/cgroup/cpu.max
  [ -n "$p" ] && [ "$q" != max ] && [ $((q / p)) -lt "$n" ] && n=$((q / p))
  echo "$n"
}
ram_gb () {
  local m l; m=$(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo)
  l=$(cat /sys/fs/cgroup/memory.max 2>/dev/null)
  [ -n "$l" ] && [ "$l" != max ] && [ $((l / 1073741824)) -lt "$m" ] && m=$((l / 1073741824))
  echo "$m"
}
n_probs () { ls probs/$1/fold_*/*.npz 2>/dev/null | wc -l; }


check () {
  local vram disk bad=0
  vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -n | head -1)
  disk=$(df -BG --output=avail "$nnUNet_raw" | tail -1 | tr -dc 0-9)
  line () { if [ "${2:-0}" -ge "$3" ]; then echo "OK    $1: $2 (at least $3)"; else echo "LOW   $1: ${2:-0} (at least $3)"; bad=1; fi; }
  line "GPUs" "$GPUS" 1
  line "memory of the smallest GPU, MiB" "$vram" 11000
  line "CPU cores" "$(n_cpu)" $((GPUS * 16))
  line "RAM, GB" "$(ram_gb)" $((GPUS * 45))
  line "free disk, GB" "$disk" 200
  python -c "import torch; assert torch.cuda.is_available(); print('OK    PyTorch', torch.__version__, 'sees', torch.cuda.device_count(), 'GPU(s)')" || bad=1
  python -c "from importlib.metadata import version as v; print('OK    nnunetv2', v('nnunetv2'))" || bad=1
  [ $bad = 0 ] && echo "This machine is fine." || echo "Something above is LOW or missing. Better fix it, or rent another machine, before you go on."
}


setup () {
  local raw=$nnUNet_raw/$DS dl=$BASE/downloads
  set -e
  if [ ! -f "$raw/dataset.json" ]; then
    mkdir -p "$dl"
    say "download"
    wget -c -q --show-progress -P "$dl" $URL
    echo "$MD5  $dl/Task03_Liver.tar" | md5sum -c -
    tar -xf "$dl/Task03_Liver.tar" -C "$dl"
    find "$dl/Task03_Liver" -name "._*" -delete
    rm -rf "$raw"
    nnUNetv2_convert_MSD_dataset -i "$dl/Task03_Liver"
  fi
  [ "$(ls "$raw/imagesTr" | wc -l)" = "$EXPECTED" ] && [ "$(ls "$raw/labelsTr" | wc -l)" = "$EXPECTED" ] \
    || { echo "Expected $EXPECTED images and labels in $raw"; exit 1; }
  rm -rf "$dl"                                       # about 55 GB no longer needed
  if [ ! -f $LOGS/preprocessed ]; then
    say "preprocessing"
    nnUNetv2_plan_and_preprocess -d 3 -c 3d_lowres 3d_fullres -npfp 8 -np 8 4
    touch $LOGS/preprocessed
  fi
  compare_with_run1
  say "setup finished"
}


compare_with_run1 () {      # same plan as in the logs of the first run, same 5 folds as in its published tables
  python - "$nnUNet_preprocessed/$DS" "$EXPECTED" <<'PY'
import ast, csv, json, sys
from pathlib import Path
from nnunetv2.utilities.crossval_split import generate_crossval_split
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

pre, expected = Path(sys.argv[1]), int(sys.argv[2])
plans = PlansManager(str(pre / "nnUNetPlans.json"))
for cfg in ("3d_lowres", "3d_fullres"):
    lines = Path(f"logs/log_{cfg}.txt").read_text(errors="ignore").splitlines()
    i = next(k for k, line in enumerate(lines) if line.startswith("Configuration name:"))
    old, new = ast.literal_eval(lines[i + 1].strip()), plans.get_configuration(cfg).configuration
    for key in ("spacing", "patch_size", "batch_size", "normalization_schemes", "batch_dice", "architecture"):
        a, b = [json.dumps([round(v, 4) for v in c[key]] if key == "spacing" else c[key]) for c in (old, new)]
        assert a == b, f"{cfg}: {key} differs from the first run.\n  first run: {a}\n  now:       {b}"
    print(f"{cfg}: same plan as in the first run")
assert "3d_cascade_fullres" in plans.available_configurations, "The plan has no 3d_cascade_fullres"

cases = sorted(p.name[:-7] for p in (pre / "gt_segmentations").glob("*.nii.gz"))
splits = generate_crossval_split(cases, seed=12345, n_splits=5)
with open("results/liver_eval_per_case.csv", encoding="utf-8") as fh:
    published = {r["case"]: int(r["fold"]) for r in csv.DictReader(fh)}
assert len(cases) == expected == len(published), f"{len(cases)} cases here, {len(published)} published"
for f, s in enumerate(splits):
    assert all(published[c] == f for c in s["val"]), f"Fold {f} differs from the published tables"
(pre / "splits_final.json").write_text(json.dumps(splits, default=list, indent=1))
print("Same 5 folds as in the published tables")
PY
}


n_val () { python -c "import json, sys; print(len(json.load(open(sys.argv[1]))[int(sys.argv[2])]['val']))" "$SPLITS" $1; }

run_job () {      # $1 = GPU, $2 = configuration, $3 = fold
  local gpu=$1 cfg=$2 f=$3 args="--npz" how="training"
  local dir=${MODEL}$cfg/fold_$f log=$LOGS/log_${cfg}_f$f.txt out=probs/$cfg/fold_$f
  if [ -f "$dir/checkpoint_final.pth" ]; then args="--val --npz"; how="validation only"
  elif [ -f "$dir/checkpoint_latest.pth" ]; then args="--c --npz"; how="continuing"; fi
  say "GPU $gpu  $cfg fold $f  $how"
  rm -f "$dir"/validation/*.npz $out/*.npz
  if CUDA_VISIBLE_DEVICES=$gpu nnUNetv2_train 3 $cfg $f -tr $TR $args >> $log 2>&1 \
     && python shrink_probabilities.py --folder "$dir/validation" --out $out --delete >> $log 2>&1 \
     && [ "$(ls $out/*.npz | wc -l)" = "$(n_val $f)" ]; then
    touch $LOGS/done_${cfg}_f$f
    say "GPU $gpu  $cfg fold $f  DONE  $(grep 'Mean Validation Dice' $log | tail -1 | sed 's/.*Mean/Mean/')"
  else
    touch $LOGS/failed_${cfg}_f$f
    say "GPU $gpu  $cfg fold $f  FAILED. Read $log"
  fi
}

lowres_ready () {      # 0 = all five folds done, 1 = still running, 2 = one failed
  local f
  for f in 0 1 2 3 4; do [ -f $LOGS/failed_3d_lowres_f$f ] && return 2; done
  for f in 0 1 2 3 4; do [ -f $LOGS/done_3d_lowres_f$f ] || return 1; done
}

worker () {      # one per GPU: takes the next free job until none is left
  local gpu=$1 job cfg f r
  for job in $JOBS; do
    cfg=${job%:*}; f=${job#*:}
    [ -f $LOGS/done_${cfg}_f$f ] && continue
    mkdir $LOGS/lock/$job 2>/dev/null || continue
    if [ $cfg = 3d_cascade_fullres ]; then           # its input is the 3d_lowres prediction of every case
      while lowres_ready; r=$?; [ $r = 1 ]; do sleep ${WAIT:-60}; done
      [ $r = 2 ] && { say "$cfg fold $f skipped: a 3d_lowres fold failed"; continue; }
    fi
    for try in 1 2; do rm -f $LOGS/failed_${cfg}_f$f; run_job $gpu $cfg $f; [ -f $LOGS/done_${cfg}_f$f ] && break; sleep ${RETRY:-60}; done
    [ -f $LOGS/done_${cfg}_f$f ] || { say "GPU $gpu stopped after two failures"; return; }
  done
}

train () {
  [ -f "$SPLITS" ] || { echo "Run setup first."; exit 1; }
  exec 9> $LOGS/running; flock -n 9 || { echo "Already running. See: bash cluster/retrain_all.sh status"; exit 1; }
  trap 'trap - INT TERM; echo "stopped"; kill 0' INT TERM      # Ctrl+C also stops the trainings
  rm -rf $LOGS/lock $LOGS/failed_*; mkdir $LOGS/lock
  if [ -z "$nnUNet_n_proc_DA" ]; then                # data loading processes per training
    # 24 as in the first run failed with two trainings: too many threads for the limit of the rented container
    local n=$(($(n_cpu) / GPUS - 2)); [ $n -gt 12 ] && n=12; [ $n -lt 6 ] && n=6; export nnUNet_n_proc_DA=$n
  fi
  say "start: $GPUS GPU(s), $nnUNet_n_proc_DA data loading processes each"
  nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv -l 10 >> $LOGS/vram.csv 2>/dev/null 9>&- &
  local smi=$! pids="" g
  for ((g = 0; g < GPUS; g++)); do
    worker $g & pids="$pids $!"
    sleep ${STAGGER:-120}                            # do not start all trainings in the same minute
  done
  wait $pids
  kill $smi 2>/dev/null
  exec 9>&-
  status
}


status () {
  local job cfg f n=0
  for job in $JOBS; do
    cfg=${job%:*}; f=${job#*:}
    if [ -f $LOGS/done_${cfg}_f$f ]; then echo "done     $cfg fold $f"; n=$((n + 1))
    elif [ -f $LOGS/failed_${cfg}_f$f ]; then echo "FAILED   $cfg fold $f   (tail -30 $LOGS/log_${cfg}_f$f.txt)"
    elif [ -d $LOGS/lock/$job ] && ! flock -n $LOGS/running true; then
      echo "running  $cfg fold $f   $(grep -oE 'Epoch [0-9]+' $LOGS/log_${cfg}_f$f.txt 2>/dev/null | tail -1)"
    else echo "waiting  $cfg fold $f"; fi
  done
  echo "$n of 15 finished"
  [ $n = 15 ] && echo "ALL DONE. Next: bash cluster/retrain_all.sh pack"
  return 0
}


test_run () {      # same steps as a real fold, but one epoch, and in its own folder that is deleted afterwards
  local t=nnUNetTrainer_1epoch dir
  [ -f "$SPLITS" ] || { echo "Run setup first."; exit 1; }
  dir=$nnUNet_results/$DS/${t}__nnUNetPlans__3d_lowres
  say "test: one epoch of 3d_lowres and its validation"
  export nnUNet_n_proc_DA=${nnUNet_n_proc_DA:-12}
  if CUDA_VISIBLE_DEVICES=0 nnUNetv2_train 3 3d_lowres 0 -tr $t --npz > $LOGS/test.txt 2>&1 \
     && python shrink_probabilities.py --folder "$dir/fold_0/validation" --out probs/test --delete >> $LOGS/test.txt 2>&1 \
     && [ "$(ls probs/test/*.npz | wc -l)" = "$(n_val 0)" ] \
     && [ "$(ls "$dir/predicted_next_stage/3d_cascade_fullres" | wc -l)" -ge "$(n_val 0)" ]; then
    say "test PASSED"; rm -rf "$dir" probs/test
  else
    say "test FAILED. Read $LOGS/test.txt"; tail -5 $LOGS/test.txt; exit 1
  fi
}


dice_table () {      # tumour and liver Dice, mean and SD over the 5 folds, as in the README of the first run
  python - "$MODEL" <<'PY'
import json, statistics as st, sys
from pathlib import Path
print("| Configuration | Tumour Dice | Liver Dice | Folds |\n|---|---|---|---|")
for cfg in ("3d_lowres", "3d_fullres", "3d_cascade_fullres"):
    means = [json.loads(p.read_text())["mean"] for p in sorted(Path(sys.argv[1] + cfg).glob("fold_*/validation/summary.json"))]
    if len(means) > 1:
        t, l = [[m[k]["Dice"] for m in means] for k in ("2", "1")]
        print(f"| {cfg} | {st.mean(t):.3f} ± {st.stdev(t):.3f} | {st.mean(l):.3f} ± {st.stdev(l):.3f} | {len(means)} |")
PY
}


pack () {
  local out=${OUT:-/workspace}
  status | tail -1
  dice_table | tee $LOGS/dice_table.md
  cp "$SPLITS" "$nnUNet_preprocessed/$DS/nnUNetPlans.json" $LOGS/
  tar -cf "$out/run2_models.tar" -C "$nnUNet_results" --exclude=checkpoint_best.pth --exclude=checkpoint_latest.pth \
      --exclude=predicted_next_stage --exclude='*.npz' $DS || exit 1
  tar -cf "$out/run2_probs_logs.tar" --exclude=$LOGS/lock --exclude=$LOGS/running probs $LOGS || exit 1
  echo "weights packed: $(tar -tf "$out/run2_models.tar" | grep -c checkpoint_final.pth) (expected 15)"
  for c in 3d_lowres 3d_fullres 3d_cascade_fullres; do echo "$c: $(n_probs $c) probability files (expected $EXPECTED)"; done
  ls -lh "$out"/run2_*.tar | awk '{print $5, $9}'
  sha256sum "$out"/run2_*.tar
}


case "$1" in
  check|setup|train|status|pack) "$1" ;;
  test) test_run ;;
  *) sed -n '2,15p' "$0" ;;
esac
