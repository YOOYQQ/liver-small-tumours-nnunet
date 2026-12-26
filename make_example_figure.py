"""
Example figure for the README: one small tumour found only by 3d_fullres, and one 3d_fullres false alarm.

Rows: (a) the small tumour, (b) the false-positive region. Columns: 3d_lowres, 3d_fullres.
Solid blue = ground truth, dashed orange = prediction.

Needs lesion_eval_3d.py in the same folder, the images and labels in nnUNet_raw, and the validation
predictions (.nii.gz) of both configurations. No GPU.

Usage:
    python make_example_figure.py                                  # liver_63, tumour 86-251-399
    python make_example_figure.py --case liver_109 --fold 3 --lesion 428-404-248

--lesion is the lesion_key column of results/liver_eval_per_lesion.csv.
Writes results/liver_example.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from lesion_eval_3d import OUT_DIR, RAW, RESULTS, STRUCTURE

BLUE, ORANGE = "#56B4E9", "#E69F00"
CONFIGS = ["3d_lowres", "3d_fullres"]


def to_display(array, reference):
    """Array on the reference grid -> array in standard radiological orientation (LPS), plus its spacing."""
    img = sitk.GetImageFromArray(array)
    img.CopyInformation(reference)
    img = sitk.DICOMOrient(img, "LPS")
    return sitk.GetArrayFromImage(img), img.GetSpacing()


def find_lesion(gt, key):
    """Mask of the ground-truth region whose bounding box starts at key = 'z-y-x'."""
    lab, _ = ndimage.label(gt, structure=STRUCTURE)
    for k, box in enumerate(ndimage.find_objects(lab), start=1):
        if "-".join(str(s.start) for s in box) == key:
            return lab == k
    raise SystemExit(f"No ground-truth region with key {key}. Check --case and --lesion.")


def largest_false_positive(gt, pred, min_voxels=10):
    lab, n = ndimage.label(pred, structure=STRUCTURE)
    size = np.bincount(lab.ravel(), minlength=n + 1)
    size[0] = 0
    size[np.unique(lab[gt])] = 0            # regions that touch a tumour are not false positives
    k = int(size.argmax())
    if size[k] < min_voxels:
        raise SystemExit("This case has no 3d_fullres false-positive region. Choose another case.")
    return lab == k


def draw(ax, image, gt, pred, z, centre, spacing, crop_mm):
    dx, dy = spacing[0], spacing[1]
    cy, cx = centre
    half = crop_mm / 2
    extent_x = (np.array([0, image.shape[2]]) - cx - 0.5) * dx      # mm relative to the centre
    extent_y = (np.array([0, image.shape[1]]) - cy - 0.5) * dy
    ax.imshow(image[z], cmap="gray", vmin=-60, vmax=180, interpolation="bilinear",
              extent=[extent_x[0], extent_x[1], extent_y[1], extent_y[0]])
    x = (np.arange(image.shape[2]) - cx) * dx
    y = (np.arange(image.shape[1]) - cy) * dy
    for mask, colour, style in [(gt[z], BLUE, "solid"), (pred[z], ORANGE, "dashed")]:
        if mask.any():
            ax.contour(x, y, mask.astype(float), levels=[0.5], colors=colour, linestyles=style, linewidths=1.6)
    ax.set_xlim(-half, half)
    ax.set_ylim(half, -half)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.plot([half - 13, half - 3], [half - 3.5] * 2, color="white", lw=2, solid_capstyle="butt")
    ax.text(half - 8, half - 5, "10 mm", color="white", ha="center", va="bottom", fontsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Dataset003_Liver")
    ap.add_argument("--label", type=int, default=2)
    ap.add_argument("--case", default="liver_63")
    ap.add_argument("--fold", type=int, default=4)
    ap.add_argument("--lesion", default="86-251-399", help="lesion_key of the small tumour")
    ap.add_argument("--trainer", default="nnUNetTrainer_250epochs")
    ap.add_argument("--crop-mm", type=float, default=70)
    args = ap.parse_args()

    ref = sitk.ReadImage(str(RAW / args.dataset / "imagesTr" / f"{args.case}_0000.nii.gz"))
    image = sitk.GetArrayFromImage(ref).astype(np.float32)
    gt = sitk.GetArrayFromImage(sitk.ReadImage(str(RAW / args.dataset / "labelsTr" / f"{args.case}.nii.gz"))) == args.label
    preds = {}
    for cfg in CONFIGS:
        path = (RESULTS / args.dataset / f"{args.trainer}__nnUNetPlans__{cfg}" / f"fold_{args.fold}" / "validation"
                / f"{args.case}.nii.gz")
        if not path.exists():
            raise SystemExit(f"Missing {path}\nCheck --fold: the case must be in the validation set of this fold.")
        preds[cfg] = sitk.GetArrayFromImage(sitk.ReadImage(str(path))) == args.label

    tumour = find_lesion(gt, args.lesion)
    false_alarm = largest_false_positive(gt, preds["3d_fullres"])
    print("Small tumour touched by:", {c: bool((preds[c] & tumour).any()) for c in CONFIGS})
    print("False alarm also touched by 3d_lowres:", bool((preds["3d_lowres"] & false_alarm).any()))

    image, spacing = to_display(image, ref)
    gt = to_display(gt.astype(np.uint8), ref)[0] > 0
    preds = {c: to_display(p.astype(np.uint8), ref)[0] > 0 for c, p in preds.items()}
    targets = [("a", "Small tumour", to_display(tumour.astype(np.uint8), ref)[0] > 0),
               ("b", "False alarm", to_display(false_alarm.astype(np.uint8), ref)[0] > 0)]

    plt.rcParams.update({"font.size": 10, "font.family": "sans-serif"})
    fig, axes = plt.subplots(2, 2, figsize=(6, 6.4))
    for row, (letter, name, mask) in enumerate(targets):
        z = int(mask.sum((1, 2)).argmax())                      # slice where the region is largest
        centre = ndimage.center_of_mass(mask[z])
        for col, cfg in enumerate(CONFIGS):
            ax = axes[row, col]
            draw(ax, image, gt, preds[cfg], z, centre, spacing, args.crop_mm)
            if row == 0:
                ax.set_title(cfg, fontsize=10)
            if col == 0:
                ax.set_ylabel(name, fontsize=10)
                ax.text(-0.14, 1.0, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="top")
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=1.6, label="Ground truth"),
                        Line2D([], [], color=ORANGE, lw=1.6, ls="dashed", label="Prediction")],
               loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.95, bottom=0.07, wspace=0.04, hspace=0.05)
    fig.savefig(OUT_DIR / "liver_example.png", dpi=200)
    print(f"Saved: {OUT_DIR / 'liver_example.png'}")


if __name__ == "__main__":
    main()
