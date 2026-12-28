# Small liver tumours in nnU-Net: resolution vs context at fixed memory
**Author:** Yousif Al-Qaysi, Baghdad, Iraq · <Teamng2023@Gmail.com>  
Research interest: small-lesion detection in 3D medical image segmentation.

A 5-fold pilot on the MSD Liver dataset (131 CT scans, 853 tumours) comparing nnU-Net's **3d_fullres** and **3d_lowres** configurations, evaluated **per tumour and by tumour size**, not only by Dice.

Both configurations train with the same patch and batch size, so they need the same GPU memory (**7.5 GB** peak). The comparison is therefore: *at a fixed memory budget, is it better to see fine detail (full resolution) or more context (downsampled images)?*

![Sensitivity by tumour size](results/liver_sensitivity_by_size.png)

## Key result

At the same training memory, full resolution detects **71% of tumours under 10 mm versus 43%** for low resolution. Mean tumour Dice hardly changes (0.592 vs 0.584), because Dice is dominated by large tumours. The price is **3.5× more false-positive regions** and **8.7× slower inference**.

The gain is not free: when both models are brought to the **same false-positive rate** by removing small predicted regions, low resolution is as good or better (see [Sensitivity at a matched false-positive rate](#sensitivity-at-a-matched-false-positive-rate)). Full resolution reaches sensitivities that low resolution cannot, but only at a higher false-positive rate.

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

### Interpretation
- At its default operating point, full resolution finds far more small tumours. The wider field of view of 3d_lowres does not recover the detail lost by downsampling.
- But the extra detections come with extra false alarms that a simple size rule cannot remove. Fine detail helps to *find* small tumours; telling them apart from look-alike regions seems to need context. This is the question of my research proposal: *how to combine full-resolution detail with enough context (e.g. attention, or a low-resolution stage) to raise small-tumour sensitivity without the false-positive and time cost?*
- Full resolution is slightly worse on the liver itself (Dice 0.936 vs 0.949), consistent with low resolution benefiting from wider context for large structures.
- Dice alone would have hidden all of this: a 0.008 Dice difference hides a 28-point sensitivity gap on the smallest tumours and a 3.5× difference in false positives.

## Design

| Item | Setting |
|---|---|
| Data | MSD Task03 Liver (from LiTS), 131 training scans, tumour = label 2 |
| Models | nnU-Net v2, `3d_lowres` vs `3d_fullres`, default plans |
| Training | `nnUNetTrainer_250epochs`, 5-fold cross-validation (nnU-Net default splits) |
| Hardware | Rented 2× RTX 4090 (vast.ai); one configuration per GPU in parallel, about 2.2 h per fold |
| Lesion | Connected region of label 2, 26-connectivity |
| Size | Equivalent sphere diameter from voxel count and spacing |
| Annotation specks | GT regions < 10 voxels or < 3 mm are not counted; predictions touching only a speck are ignored |
| Detected | Any predicted tumour voxel overlaps the GT tumour (also reported: IoU ≥ 0.5) |
| False positive | Predicted region ≥ 10 voxels touching no GT tumour voxel |
| VRAM | `nvidia-smi` log during fold 0 training, peak per GPU |
| Inference time | Fold 0 validation cases (27) predicted on one RTX 4090, one configuration after the other; includes model loading and export |

## Limitations
- One dataset and one training length (250 epochs). The trade-off may differ for other organs or longer training.
- Fold-level statistics use only n = 5 folds. Lesions within a case are not independent (the 395 small tumours sit in 71 cases), so lesion-level p-values are a guide only.
- "Any overlap" is a lenient detection criterion; the IoU ≥ 0.5 numbers show that boundaries of small tumours are still poor in both models.
- VRAM was logged for fold 0 only, and inference time was measured once on fold 0 cases.
- Operating points were varied only by removing small predicted regions. A threshold on the predicted probability (a full FROC analysis) could give a different picture; it needs predictions saved with probabilities.
- MSD Lung was screened first and dropped: most of its labelled regions were tiny annotation specks, leaving too few real small lesions.

## Repository contents
| File | Purpose |
|---|---|
| `lesion_stats.py` | Counts and sizes the GT tumours before training |
| `lesion_eval_3d.py` | Lesion-level evaluation of the 5-fold validation predictions |
| `summarize_liver.py` | Final table, Dice statistics and figure |
| `fp_tradeoff.py` | Sensitivity vs false positives when small predicted regions are removed |
| `cluster/` | Shell scripts used on the rented machine (training in parallel, timing) |
| `logs/` | Training logs, `vram.csv`, `predict_time.txt` |
| `results/` | GT lesion statistics, per-lesion and per-case evaluation, final table, figure |
| `bootstrap_by_case.py` | 95% confidence intervals by resampling patients |
| `make_example_figure.py` | Example figure: one small tumour and one false alarm |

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
```
Paths to `nnUNet_raw` and `nnUNet_results` are set at the top of each script.
The versions in `requirements.txt` are from my own PC, where I ran the evaluation. Training ran on a rented machine.
## Next step
nnU-Net's `3d_cascade_fullres` runs full resolution with the low-resolution prediction as extra input, i.e. detail plus context. Comparing it with the two configurations here, at matched false-positive rates, is the direct test of the explanation above.
Primary comparison, fixed before the second run: sensitivity for tumours under 10 mm at 0.65 false-positive regions per case.

## Related work in this series
- [kvasir-unet-ablation](https://github.com/YOOYQQ/kvasir-unet-ablation): U-Net ablations and nnU-Net baseline on Kvasir-SEG, where the lesion-level evaluation used here was first developed.
- [hippocampus-2d-vs-3d](https://github.com/YOOYQQ/hippocampus-2d-vs-3d): nnU-Net 2d vs 3d_fullres on MSD Hippocampus, my first 3D experiment.

## References
- Isensee F. et al. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods* 18, 203–211 (2021).
- Antonelli M. et al. The Medical Segmentation Decathlon. *Nature Communications* 13, 4128 (2022).
- Bilic P. et al. The Liver Tumor Segmentation Benchmark (LiTS). *Medical Image Analysis* 84, 102680 (2023).
