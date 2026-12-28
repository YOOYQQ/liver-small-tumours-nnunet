"""
Turn nnU-Net's validation .npz files (all classes, float) into small files with the tumour probability only.

One nnU-Net .npz of a large scan holds about 3 GB before compression. FROC needs only the tumour channel, so
this keeps that channel as 16-bit integers, sets values under --floor to 0 and crops to what is left.

Output, one file per case, <out>/<case>.npz:
    prob    uint16, tumour probability * 65535, cropped
    offset  start of the crop in the full volume (z, y, x)
    shape   full volume shape (z, y, x)

Usage:
    python shrink_probabilities.py --folder <...>/fold_0/validation --out probs/3d_lowres/fold_0 --delete
"""
import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, required=True, help="nnU-Net validation folder with the .npz files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", type=int, default=2, help="tumour channel (Liver: 2)")
    ap.add_argument("--floor", type=float, default=0.01, help="probabilities below this are stored as 0")
    ap.add_argument("--delete", action="store_true", help="delete each large .npz after its small copy is checked")
    args = ap.parse_args()

    files = sorted(args.folder.glob("*.npz"))
    assert files, f"No .npz in {args.folder}. Was the validation run with --npz?"
    args.out.mkdir(parents=True, exist_ok=True)

    for f in files:
        with np.load(f) as d:
            p = d["probabilities"][args.label]
        shape = p.shape
        p = np.where(p >= args.floor, p, 0)
        found = ndimage.find_objects((p > 0).astype(np.uint8))
        box = found[0] if found else (slice(0, 1),) * 3         # no tumour probability anywhere
        q = np.rint(p[box] * 65535).astype(np.uint16)
        target = args.out / f.name
        np.savez_compressed(target, prob=q, offset=[s.start for s in box], shape=shape)

        with np.load(target) as d:                              # read back before deleting anything
            assert np.array_equal(d["prob"], q) and tuple(d["shape"]) == shape
        if args.delete:
            f.unlink()
        print(f"{f.stem}: max p {p.max():.3f}, {target.stat().st_size / 1e6:.1f} MB")
    print(f"{len(files)} cases -> {args.out}")


if __name__ == "__main__":
    main()
