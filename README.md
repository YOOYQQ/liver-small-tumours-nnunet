# Small liver tumours in nnU-Net: resolution vs context at fixed memory
**Author:** Yousif Al-Qaysi, Baghdad, Iraq · <Teamng2023@Gmail.com>  
Research interest: small-lesion detection in 3D medical image segmentation.

A 5-fold pilot on the MSD Liver dataset (131 CT scans, 853 tumours) comparing nnU-Net's **3d_fullres** and **3d_lowres** configurations, evaluated **per tumour and by tumour size**, not only by Dice.

Both configurations train with the same patch and batch size, so they need the same GPU memory (**7.5 GB** peak). The comparison is therefore: *at a fixed memory budget, is it better to see fine detail (full resolution) or more context (downsampled images)?*

![Sensitivity by tumour size](results/liver_sensitivity_by_size.png)

## Key result

At the same training memory, full resolution detects **71% of tumours under 10 mm versus 43%** for low resolution. Mean tumour Dice hardly changes (0.592 vs 0.584), because Dice is dominated by large tumours. The price is **3.5× more false-positive regions** and **8.7× slower inference**.

The gain is not free. **At the same false-positive rate (0.65 per case), both configurations find about the same share of small tumours** (0.42 for low resolution, 0.44 for full resolution). Full resolution reaches a higher sensitivity only by accepting more false alarms. nnU-Net's cascade, which gives the full-resolution network the low-resolution prediction as an extra input, did not improve on either of them. Both results come from a second training run with a FROC analysis, see [Second run](#second-run-froc-and-the-cascade).

The table below, the example and the size filter are from the first run.

| Metric | 3d_lowres | 3d_fullres |
|---|---|---|
| Tumour Dice (5 folds) | 0.584 ± 0.053 | 0.592 ± 0.053 |
| Liver Dice (5 folds) | 0.949 ± 0.019 | 0.936 ± 0.017 |
| Sensitivity <10 mm (n=395) | 0.427 ± 0.049 | **0.706 ± 0.078** |
| Sensitivity 10–20 mm (n=262) | 0.822 ± 0.035 | **0.917 ± 0.062** |
| Sensitivity 20–30 mm (n=103) | 0.885 ± 0.116 | 0.955 ± 0.063 |
| Sensitivity ≥30 mm (n=93) | 0.953 ± 0.051 | 0.977 ± 0.034 |
| Sensitivity, all tumours (n=853) | 0.679 ± 0.068 | **0.837 ± 0.073** |
| Sensitivity IoU ≥ 0.5, all | 0.413 ± 0.083 | 0.527 ± 0.083 |
| False-positive regions per case | **0.65 ± 0.26** | 2.25 ± 0.63 |
| Peak VRAM, training (GB, fold 0) | 7.5 | 7.5 |
| Inference time per case (s, fold 0) | **6.6** | 57.1 |

Values are mean ± SD over the 5 cross-validation folds. Sensitivity uses "any overlap" unless stated.

**Paired view (same tumours, both models).** Tumours under 10 mm found by only one of the two models: 108 by fullres only, 5 by lowres only. For 10–20 mm: 27 vs 3. Above 30 mm: 2 vs 0. The advantage of full resolution grows as tumours get smaller and almost disappears for large tumours.

### Example case

![Example case](results/liver_example.png)

*One selected case (liver_63), not a typical one. (a) A 6.9 mm tumour found by 3d_fullres and missed by 3d_lowres. (b) A false alarm from 3d_fullres: a slightly darker area with no tumour in the ground truth. Solid blue: ground truth. Dashed orange: prediction.*

### How sure are these differences?

The table shows the 3d_fullres result minus the 3d_lowres result, so a positive number means 3d_fullres is higher. To get the 95% confidence intervals, I resampled the patients 10,000 times, not the single tumours, because one patient can have many tumours. Here all tumours are counted together, so the difference for small tumours is 0.261, while the average over the 5 folds in the first table gives 0.279.

| Measure | Cases | Tumours | Difference | 95% CI |
|---|---|---|---|---|
| Sensitivity <10 mm | 71 | 395 | +0.261 | +0.196 to +0.312 |
| Sensitivity 10–20 mm | 83 | 262 | +0.092 | +0.059 to +0.129 |
| Sensitivity 20–30 mm | 50 | 103 | +0.068 | +0.017 to +0.135 |
| Sensitivity ≥30 mm | 48 | 93 | +0.022 | +0.000 to +0.058 |
| Sensitivity, all tumours | 118 | 853 | +0.159 | +0.127 to +0.189 |
| False-positive regions per case | 131 | – | +1.595 | +1.122 to +2.137 |

Script: `bootstrap_by_case.py`

## Sensitivity at a matched false-positive rate

Predicted tumour regions below a volume threshold (0–500 mm³) were removed and the evaluation repeated (`fp_tradeoff.py`). Threshold 0 reproduces the table above.

![Sensitivity vs false positives](results/liver_fp_tradeoff.png)

| Configuration, min. region | Sensitivity <10 mm | Sensitivity, all | FP regions per case |
|---|---|---|---|
| 3d_lowres, 0 mm³ (none) | 0.427 ± 0.049 | 0.679 ± 0.068 | 0.65 ± 0.26 |
| 3d_fullres, 0 mm³ (none) | 0.706 ± 0.078 | 0.837 ± 0.073 | 2.25 ± 0.63 |
| 3d_fullres, 200 mm³ | 0.263 ± 0.037 | 0.631 ± 0.081 | 0.82 ± 0.27 |
| 3d_fullres, 500 mm³ | 0.076 ± 0.026 | 0.498 ± 0.113 | 0.54 ± 0.13 |

- Size filtering does not separate false positives from true small tumours: even at 500 mm³, 3d_fullres keeps 0.54 false-positive regions per case, while most small true tumours are removed.
- Where the two curves overlap (about 0.55–0.65 FP per case), **3d_lowres has the higher sensitivity**, for small tumours and overall. It stays ahead even when 3d_fullres is allowed more false positives: at 0.82 FP per case (200 mm³), 3d_fullres finds 0.26 of tumours under 10 mm, against 0.43 for 3d_lowres at 0.65.
- Full resolution therefore extends the curve to higher sensitivity at a higher false-positive rate; it does not move it upwards.
- **This lead of 3d_lowres comes from the size filter.** The filter removes small regions, so it removes small true tumours first. In the second run the same filter put 3d_lowres ahead again, but with a threshold on the tumour probability the two configurations were about equal (next section).

## Second run: FROC and the cascade

The weights of the first run were not kept, and a FROC analysis needs the predicted probabilities. I therefore trained both configurations again, with the same plan, the same folds and the same number of epochs, and added `3d_cascade_fullres`. All numbers in this section come from the second run.

### At the default setting

| Metric | 3d_lowres | 3d_fullres | 3d_cascade_fullres |
|---|---|---|---|
| Tumour Dice | 0.588 ± 0.048 | 0.591 ± 0.034 | 0.589 ± 0.046 |
| Liver Dice | 0.950 ± 0.018 | 0.937 ± 0.014 | 0.952 ± 0.019 |
| Sensitivity <10 mm (n=395) | 0.403 ± 0.058 | 0.696 ± 0.089 | 0.645 ± 0.102 |
| Sensitivity 10–20 mm (n=262) | 0.858 ± 0.038 | 0.914 ± 0.068 | 0.922 ± 0.025 |
| Sensitivity 20–30 mm (n=103) | 0.925 ± 0.079 | 0.955 ± 0.063 | 0.951 ± 0.057 |
| Sensitivity ≥30 mm (n=93) | 0.953 ± 0.051 | 0.977 ± 0.034 | 0.965 ± 0.035 |
| Sensitivity, all tumours (n=853) | 0.686 ± 0.038 | 0.831 ± 0.086 | 0.805 ± 0.074 |
| False-positive regions per case | 0.66 ± 0.25 | 2.48 ± 0.48 | 2.36 ± 0.80 |

The first run repeats: full resolution finds many more small tumours and makes many more false alarms. The cascade has about as many false alarms as 3d_fullres (difference −0.12 per case, 95% CI −0.62 to +0.38), but finds fewer tumours under 10 mm (all tumours counted together: −0.066, 95% CI −0.115 to −0.006).

### At the same false-positive rate

The main comparison was fixed in this README before the second run was trained: **sensitivity for tumours under 10 mm at 0.65 false-positive regions per case**.

| Comparison (tumours <10 mm, 0.65 FP per case) | Planned: probability threshold | Check: highest probability per region | Check: mean probability per region |
|---|---|---|---|
| 3d_fullres − 3d_lowres | +0.012 (−0.078 to +0.108) | +0.048 (−0.045 to +0.130) | +0.043 (−0.031 to +0.132) |
| 3d_cascade_fullres − 3d_lowres | −0.145 (−0.255 to −0.023) | −0.106 (−0.239 to +0.038) | −0.018 (−0.090 to +0.079) |
| 3d_cascade_fullres − 3d_fullres | −0.157 (−0.244 to −0.056) | −0.154 (−0.275 to −0.033) | −0.061 (−0.147 to +0.018) |

Difference in sensitivity with its 95% confidence interval, from resampling patients 2,000 times.

I added the two checks after seeing the planned result. In the planned analysis the threshold cuts regions voxel by voxel, and in one case (liver_43) the false regions of 3d_fullres broke up: their number rose from 7 at a threshold of 0.5 to 236 at 0.98. In the checks, each predicted region gets one score and is kept or removed as a whole.

![FROC with one score per region](results/run2/liver_froc_candidates.png)

*FROC curves with one score per region (highest tumour probability). Dotted line: 0.65 false positives per case. The curves of the planned analysis are in `results/run2/liver_froc.png`.*

- **Full vs low resolution:** no clear difference in any of the three analyses. The intervals still allow a difference of about 0.1.
- **Cascade:** no analysis shows a gain. How large the loss is depends on the score, and against 3d_lowres it is clear only in the planned analysis. I therefore conclude that the cascade did not help here, not that it is worse than low resolution.
- **Where the cascade's false alarms come from (not a planned analysis):** only 16% of them were already in the 3d_lowres prediction, so it does not simply copy them. But these are among its most confident ones: their median score is 0.9997, against 0.9996 for the true tumours that 3d_lowres had also found. In 3d_fullres the same two medians are 0.9992 and 1.0000. This may be why the cascade loses tumours at strict thresholds.

## Interpretation
- At its default setting, full resolution finds far more small tumours, in both runs. The wider field of view of 3d_lowres does not recover the detail lost by downsampling.
- The extra detections come with extra false alarms. At the same false-positive rate the advantage is gone, so 3d_fullres is not clearly better at telling small tumours from look-alike regions.
- Giving the network the low-resolution prediction as an extra input is the simplest way to combine detail and context, and it was not enough here. This does not show that a better way exists. It is the question of my research proposal: *how to combine full-resolution detail with enough context (e.g. with attention) to raise small-tumour sensitivity without more false alarms?*
- The way of matching false positives matters. A size filter and a probability threshold gave different answers for the same predictions.
- Full resolution is slightly worse on the liver itself (Dice 0.936 vs 0.949 in the first run), consistent with low resolution benefiting from wider context for large structures. The cascade recovers this (0.952 in the second run).
- Dice alone would have hidden all of this: in the second run the three tumour Dice values differ by 0.003, while sensitivity for the smallest tumours ranges from 0.40 to 0.70.

## Design

| Item | Setting |
|---|---|
| Data | MSD Task03 Liver (from LiTS), 131 training scans, tumour = label 2 |
| Models | nnU-Net v2, `3d_lowres` and `3d_fullres`, default plans; `3d_cascade_fullres` in the second run |
| Training | `nnUNetTrainer_250epochs`, 5-fold cross-validation (nnU-Net default splits) |
| Hardware | Rented 2× RTX 4090 (vast.ai); one configuration per GPU in parallel, about 2.2 h per fold. Second run: 15 trainings on the same type of machine |
| Lesion | Connected region of label 2, 26-connectivity |
| Size | Equivalent sphere diameter from voxel count and spacing |
| Annotation specks | GT regions < 10 voxels or < 3 mm are not counted; predictions touching only a speck are ignored |
| Detected | Any predicted tumour voxel overlaps the GT tumour (also reported: IoU ≥ 0.5) |
| False positive | Predicted region ≥ 10 voxels touching no GT tumour voxel |
| FROC | Tumour probability thresholds from 0.02 to 0.9999; predictions saved with probabilities (second run) |
| VRAM | `nvidia-smi` log during fold 0 training, peak per GPU (first run) |
| Inference time | Fold 0 validation cases (27) predicted on one RTX 4090, one configuration after the other; includes model loading and export |

## Limitations
- One dataset and one training length (250 epochs). The trade-off may differ for other organs or longer training.
- Fold-level statistics use only n = 5 folds. Lesions within a case are not independent (the 395 small tumours sit in 71 cases), so lesion-level p-values are a guide only.
- "Any overlap" is a lenient detection criterion; the IoU ≥ 0.5 numbers show that boundaries of small tumours are still poor in both models.
- VRAM was logged for fold 0 only, and inference time was measured once on fold 0 cases. In the second run the cascade also needed 7.5 GB for training (checked in folds 1 and 2). Its inference time was not measured; it also needs a 3d_lowres prediction first.
- Each configuration was trained once per fold in each run, so the confidence intervals cover differences between patients, not between trainings.
- The planned FROC curve of 3d_fullres is not reliable above 1 false positive per case, because one case (liver_43) adds many small regions there.
- In the cascade, the 3d_lowres predictions used for training come from models that may have seen the validation cases of that fold. This is nnU-Net's standard design.
- MSD Lung was screened first and dropped: most of its labelled regions were tiny annotation specks, leaving too few real small lesions.

## Repository contents
| File | Purpose |
|---|---|
| `lesion_stats.py` | Counts and sizes the GT tumours before training |
| `lesion_eval_3d.py` | Lesion-level evaluation of the 5-fold validation predictions |
| `summarize_liver.py` | Final table, Dice statistics and figure |
| `fp_tradeoff.py` | Sensitivity vs false positives when small predicted regions are removed |
| `bootstrap_by_case.py` | 95% confidence intervals by resampling patients |
| `make_example_figure.py` | Example figure: one small tumour and one false alarm |
| `shrink_probabilities.py` | Keeps only the tumour probability of nnU-Net's large `.npz` files |
| `froc_eval.py`, `froc_compare.py` | FROC with a probability threshold, and sensitivity at the same false-positive rate |
| `froc_candidates.py` | Check: FROC with one score per predicted region |
| `cluster/` | Shell scripts used on the rented machine; `retrain_all.sh` is the whole second run |
| `logs/`, `logs_run2/` | Training logs of the first and the second run |
| `results/`, `results/run2/` | Tables and figures of the first and the second run |

## Reproduce
```bash
pip install -r requirements.txt
# nnU-Net data: MSD Task03_Liver converted to Dataset003_Liver
nnUNetv2_plan_and_preprocess -d 3 -c 3d_lowres 3d_fullres
# training: see cluster/run_parallel.sh (fold 0) and cluster/run_folds.sh (folds 1-4)
python lesion_stats.py --dataset Dataset003_Liver --label 2
python lesion_eval_3d.py
python summarize_liver.py
python fp_tradeoff.py

# second run, on the rented machine: data, 15 trainings, probabilities
bash cluster/retrain_all.sh setup
bash cluster/retrain_all.sh train
bash cluster/retrain_all.sh pack
# then on the PC, with the results and probs/ copied back
python lesion_eval_3d.py --configs 3d_lowres 3d_fullres 3d_cascade_fullres
python bootstrap_by_case.py --a 3d_cascade_fullres --b 3d_fullres
python froc_eval.py --configs 3d_lowres 3d_fullres 3d_cascade_fullres
python froc_compare.py --configs 3d_lowres 3d_fullres 3d_cascade_fullres
python froc_candidates.py
```
The scripts write to `results/`; I moved the files of the second run to `results/run2/`.
Paths to `nnUNet_raw` and `nnUNet_results` are set at the top of each script.
The versions in `requirements.txt` are from my own PC, where I ran the evaluation. Training ran on a rented machine; the second run used the same nnU-Net version (2.8.1).

## Next step
The cascade passes on only the final low-resolution prediction. The next question is whether richer context, for example attention inside the full-resolution network, helps where the cascade did not. It should be judged at the same false-positive rate from the start.

## Related work in this series
- [kvasir-unet-ablation](https://github.com/YOOYQQ/kvasir-unet-ablation): U-Net ablations and nnU-Net baseline on Kvasir-SEG, where the lesion-level evaluation used here was first developed.
- [hippocampus-2d-vs-3d](https://github.com/YOOYQQ/hippocampus-2d-vs-3d): nnU-Net 2d vs 3d_fullres on MSD Hippocampus, my first 3D experiment.

## References
- Isensee F. et al. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods* 18, 203–211 (2021).
- Antonelli M. et al. The Medical Segmentation Decathlon. *Nature Communications* 13, 4128 (2022).
- Bilic P. et al. The Liver Tumor Segmentation Benchmark (LiTS). *Medical Image Analysis* 84, 102680 (2023).
