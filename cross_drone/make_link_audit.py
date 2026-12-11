"""Build image sheets for auditing cross-drone ID links (e.g. by a VLM or a human).

For N random linked vehicles of a recording, take a frame where both drones see it and put the
A crop and the B crop side by side. A few deliberately wrong pairs (decoys: B crop of a different
vehicle at the same moment) are mixed in to check that the reviewer is actually discriminating.
Writes audit_XX/pair_###.jpg and audit_XX/key.csv (truth; not to be shown to the reviewer).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def crop(video, frame, box, pad=60, size=256):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
    ok, img = cap.read()
    cap.release()
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    h = max(x2 - x1, y2 - y1) / 2 + pad
    X1, Y1 = int(max(cx - h, 0)), int(max(cy - h, 0))
    X2, Y2 = int(min(cx + h, img.shape[1])), int(min(cy + h, img.shape[0]))
    c = img[Y1:Y2, X1:X2]
    cv2.rectangle(c, (int(x1 - X1), int(y1 - Y1)), (int(x2 - X1), int(y2 - Y1)), (0, 255, 255), 2)
    return cv2.resize(c, (size, size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--a_dir", required=True)
    ap.add_argument("--b_dir", required=True)
    ap.add_argument("--rec", type=int, default=1)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--decoys", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out_dir)
    rid = f"{a.rec:02d}"
    fa = next(out.glob(f"{rid}_A_*.csv"))
    fb = next(out.glob(f"{rid}_B_*.csv"))
    va = Path(a.a_dir) / (fa.stem.split("_", 2)[2] + ".MP4")
    vb = Path(a.b_dir) / (fb.stem.split("_", 2)[2] + ".MP4")
    A, B = pd.read_csv(fa), pd.read_csv(fb)
    j = A.merge(B, on=["global_id", "frame"], suffixes=("_a", "_b"))
    j = j[j.speed_a > 5]
    rng = np.random.default_rng(a.rec)
    gids = rng.choice(j.global_id.unique(), size=min(a.n, j.global_id.nunique()), replace=False)
    decoy_set = set(rng.choice(len(gids), size=a.decoys, replace=False))
    d = out / f"audit_{rid}"
    d.mkdir(exist_ok=True)
    key = []
    for i, gid in enumerate(gids):
        rows = j[j.global_id == gid]
        r = rows.iloc[len(rows) // 2]
        ra = (r.x_min_a, r.y_min_a, r.x_max_a, r.y_max_a)
        rb = (r.x_min_b, r.y_min_b, r.x_max_b, r.y_max_b)
        truth = "same"
        if i in decoy_set:
            others = B[(B.frame == r.frame) & (B.global_id != gid)]
            if len(others):
                o = others.iloc[rng.integers(len(others))]
                rb = (o.x_min, o.y_min, o.x_max, o.y_max)
                truth = "different"
        ca = crop(va, r.frame_index_a, ra)
        cb = crop(vb, r.frame_index_b, rb)
        sheet = np.hstack([ca, np.full((256, 8, 3), 255, np.uint8), cb])
        cv2.imwrite(str(d / f"pair_{i:03d}.jpg"), sheet)
        key.append(dict(pair=f"pair_{i:03d}.jpg", global_id=int(gid), frame=int(r.frame), truth=truth))
    pd.DataFrame(key).to_csv(d / "key.csv", index=False)
    print(f"{len(key)} pairs in {d}")


if __name__ == "__main__":
    main()
