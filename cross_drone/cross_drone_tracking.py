"""Cross-drone vehicle tracking for two hovering nadir drones (A, B) with overlapping views.

Input: per-drone, per-video tracking CSVs written by
  monitoring_tools/src/speed_estimation/drone_batch.py   (geo-trax YOLOv8s + ByteTrack)
and the original videos. Recordings are paired by order: A video i <-> B video i.

Steps (per recording = one A/B video pair):
  1. register  : SIFT homographies, every KEY_STEP frames, of each video onto its drone's reference
                 frame (absorbs hover drift), plus one A_ref -> B_ref ground-plane homography.
                 Everything ends up in one fixed world frame (metres), shared by all recordings.
  2. sync      : A starts a few seconds after B. Coarse offset from the MP4 creation_time, refined
                 to the frame by minimising the distance between A and B detections in the overlap.
  3. match     : A tracklets and B tracklets that stay within MATCH_DIST_M of each other in the
                 overlap are joined (greedy on evidence, union-find, no two same-drone tracklets that
                 coexist in time may share an ID) -> global_id, unique within the recording.
  4. fuse      : one trajectory per global_id (weighted mean where both drones see it), smoothed
                 (Savitzky-Golay), velocity / acceleration / heading in metres.
  5. export    : highD/inD-style tracks.csv / tracksMeta.csv / recordingMeta.csv + background image,
                 per-drone pixel CSVs (old schema + global_id), trajectory plot.
  6. render    : per-drone annotated videos and a stitched A+B video, every vehicle with its trail.

Usage:
  ~/.conda/envs/supervision/bin/python -s cross_drone_tracking.py \
      --a_dir A_videos --b_dir B_videos --raw_dir per_drone_raw --out_dir OUT [--no_render]
"""
import argparse
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree

KEY_STEP = 300            # frames between registration keyframes (10 s)
SIFT_W = 1920             # images are downscaled to this width for feature matching
BORDER_INSET = 60         # px (4K) shaved off each frame edge when building the overlap polygon
SYNC_SEARCH_S = 60          # +/- seconds searched around the creation_time offset
MATCH_STEP = 2            # sample every n-th master frame when collecting match evidence
MATCH_DIST_M = 2.5        # A/B detections closer than this count as "same place"
MIN_CLOSE = 8             # sampled frames of agreement needed to join two tracklets (~0.5 s)
MIN_CLOSE_FRAC = 0.5      # ... and at least this share of their common time in the overlap
MAX_INTERP_GAP = 60       # frames; gaps up to 2 s inside a trajectory are interpolated
STOP_SPEED_MS = 0.4       # |v| below this is reported as 0 (stationary / queueing)
TRAIL_FRAMES = 150        # 5 s trail in the videos
LOCAL_TZ = timezone(timedelta(hours=2))   # Cyprus, winter (EET)
CLASS_IDS = {"car": 0, "bus": 1, "truck": 2, "motorcycle": 3}


# ----------------------------------------------------------------------------------------- utils
def creation_time(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=creation_time",
                          "-of", "default=nw=1:nk=1", str(video)], capture_output=True, text=True).stdout
    return datetime.fromisoformat(out.strip().replace("Z", "+00:00"))


def video_meta(video):
    cap = cv2.VideoCapture(str(video))
    m = dict(fps=cap.get(cv2.CAP_PROP_FPS), n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
             w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return m


def read_frames(video, idxs):
    cap = cv2.VideoCapture(str(video))
    out = {}
    for i in sorted(idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            out[i] = f
    cap.release()
    return out


_sift = None


def features(img):
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create(8000)
    s = SIFT_W / img.shape[1]
    g = cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    kp, d = _sift.detectAndCompute(g, None)
    return np.float32([k.pt for k in kp]) / s, d


def match_points(f1, f2, ratio=0.75):
    fl = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
    m = fl.knnMatch(f1[1], f2[1], k=2)
    g = [a for a, b in (x for x in m if len(x) == 2) if a.distance < ratio * b.distance]
    return f1[0][[a.queryIdx for a in g]], f2[0][[a.trainIdx for a in g]]


def fit_h(p1, p2, thr=6.0):
    H, mask = cv2.findHomography(p1, p2, cv2.RANSAC, thr, maxIters=10000, confidence=0.999)
    return H / H[2, 2], int(mask.sum()), len(p1)


def apply_h(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def interp_h(kf, Hs, frames):
    """Per-row homography, linearly interpolated between keyframes. Returns (N,3,3)."""
    kf = np.asarray(kf)
    Hs = np.asarray(Hs)
    f = np.clip(np.asarray(frames, float), kf[0], kf[-1])
    i = np.clip(np.searchsorted(kf, f, side="right") - 1, 0, len(kf) - 2)
    w = ((f - kf[i]) / (kf[i + 1] - kf[i]))[:, None, None]
    return (1 - w) * Hs[i] + w * Hs[i + 1]


def apply_h_rows(Hrows, pts):
    p = np.einsum("nij,nj->ni", Hrows, np.c_[pts, np.ones(len(pts))])
    return p[:, :2] / p[:, 2:3]


# ------------------------------------------------------------------------------- 1. registration
def register(pairs, work):
    cache = work / "registration.json"
    if cache.exists():
        return json.loads(cache.read_text())
    (a0, b0) = pairs[0]
    refA = features(read_frames(a0, [0])[0])
    # B reference frame at (roughly) the same moment as A frame 0 -> more shared texture
    off0 = round((creation_time(a0) - creation_time(b0)).total_seconds() * video_meta(b0)["fps"])
    refB = features(read_frames(b0, [off0])[off0])

    # A_ref -> B_ref from several synchronous frame pairs, one RANSAC over all matches
    P1, P2 = [], []
    for fa in (0, 1500, 3000, 4500, 6000):
        fr_a = read_frames(a0, [fa])
        fr_b = read_frames(b0, [fa + off0])
        if fa not in fr_a or fa + off0 not in fr_b:
            continue
        fa_feat, fb_feat = features(fr_a[fa]), features(fr_b[fa + off0])
        # bring both into their drone's ref frame first
        Ha, _, _ = fit_h(*match_points(fa_feat, refA))
        Hb, _, _ = fit_h(*match_points(fb_feat, refB))
        p1, p2 = match_points(fa_feat, fb_feat)
        P1.append(apply_h(Ha, p1))
        P2.append(apply_h(Hb, p2))
    H_AB, inl, tot = fit_h(np.vstack(P1), np.vstack(P2), thr=8.0)
    print(f"A_ref->B_ref homography: {inl}/{tot} inliers", flush=True)

    reg = {"H_AB": H_AB.tolist(), "H_AB_inliers": [inl, tot], "videos": {}}
    for a, b in pairs:
        for drone, v, ref in (("A", a, refA), ("B", b, refB)):
            n = video_meta(v)["n"]
            kf = list(range(0, n, KEY_STEP)) + ([n - 1] if (n - 1) % KEY_STEP else [])
            frames = read_frames(v, kf)
            kf = sorted(frames)
            Hs, inls = [], []
            for k in kf:
                H, i, t = fit_h(*match_points(features(frames[k]), ref))
                Hs.append(H.tolist())
                inls.append(i)
            reg["videos"][Path(v).stem] = {"drone": drone, "kf": kf, "H": Hs, "inliers": inls}
            drift = np.array([apply_h(np.array(H), [[1920, 1080]])[0] - [1920, 1080] for H in Hs])
            print(f"  {drone} {Path(v).name}: {len(kf)} keyframes, min inliers {min(inls)}, "
                  f"drift vs ref max {np.abs(drift).max():.1f} px", flush=True)
    cache.write_text(json.dumps(reg))
    return reg


def world_frame(reg, wh):
    """Canvas (B_ref pixel frame shifted to positive coords) covering A and B footprints."""
    W, H = wh
    rect = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    A_in_B = apply_h(np.array(reg["H_AB"]), rect)
    allp = np.vstack([rect, A_in_B])
    tx, ty = -np.floor(allp.min(0))
    cw, ch = np.ceil(allp.max(0) + [tx, ty]).astype(int)
    T = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1.0]])
    ins = np.float32([[BORDER_INSET, BORDER_INSET], [W - BORDER_INSET, BORDER_INSET],
                      [W - BORDER_INSET, H - BORDER_INSET], [BORDER_INSET, H - BORDER_INSET]])
    a_poly = apply_h(T @ np.array(reg["H_AB"]), ins).astype(np.float32)
    b_poly = apply_h(T, ins).astype(np.float32)
    _, ov = cv2.intersectConvexConvex(a_poly, b_poly)
    return dict(T=T, size=(int(cw), int(ch)), overlap=ov.reshape(-1, 2), a_poly=a_poly, b_poly=b_poly)


def video_to_canvas(reg, wf, stem, frames):
    v = reg["videos"][stem]
    Hrows = interp_h(v["kf"], v["H"], frames)
    M = wf["T"] @ (np.array(reg["H_AB"]) if v["drone"] == "A" else np.eye(3))
    return np.einsum("ij,njk->nik", M, Hrows)


# --------------------------------------------------------------------------- 2-3. sync and match
def load_drone(raw_dir, drone, stem, reg, wf, ppm, wh):
    df = pd.read_csv(raw_dir / drone / f"{stem}.csv")
    df["drone"] = drone
    df["cx"] = (df.x_min + df.x_max) / 2
    df["cy"] = (df.y_min + df.y_max) / 2
    Hc = video_to_canvas(reg, wf, stem, df.frame_index.to_numpy())
    c = apply_h_rows(Hc, df[["cx", "cy"]].to_numpy())
    df["u"], df["v"] = c[:, 0], c[:, 1]
    # box size in metres (corners through the same homography)
    p1 = apply_h_rows(Hc, df[["x_min", "y_min"]].to_numpy())
    p2 = apply_h_rows(Hc, df[["x_max", "y_max"]].to_numpy())
    df["bw_m"] = np.abs(p2[:, 0] - p1[:, 0]) / ppm
    df["bh_m"] = np.abs(p2[:, 1] - p1[:, 1]) / ppm
    df["in_overlap"] = MplPath(wf["overlap"]).contains_points(c)
    W, H = wh
    df["edge_px"] = np.clip(np.minimum.reduce([df.cx, W - df.cx, df.cy, H - df.cy]), 1, None)
    return df


def estimate_offset(A, B, off0, ppm):
    """B frame = A frame + offset. Pick the offset that best superimposes moving vehicles.

    Score = share of moving A detections in the overlap with a moving B detection within 1.5 m.
    The MP4 creation_time is NOT reliable here (said +4 s, true offset was ~-0.3 s), so search
    +/- SYNC_SEARCH_S around it coarsely, then refine to the frame."""
    a = A[A.in_overlap & (A.speed > 15)]
    b = B[B.in_overlap & (B.speed > 15)]
    btree = {f: cKDTree(g[["u", "v"]].to_numpy()) for f, g in b.groupby("frame_index")}
    ag = [(f, g[["u", "v"]].to_numpy()) for f, g in a.groupby("frame_index") if f % 6 == 0]
    scores = {}

    def score(off):
        if off not in scores:
            hit = tot = 0
            for f, p in ag:
                t = btree.get(f + off)
                if t is not None:
                    hit += int((t.query(p)[0] < 1.5 * ppm).sum())
                    tot += len(p)
            scores[off] = hit / max(tot, 1)
        return scores[off]

    rng = int(SYNC_SEARCH_S * 30)
    coarse = max(range(off0 - rng, off0 + rng + 1, 3), key=score)
    best = max(range(coarse - 3, coarse + 4), key=score)
    return best, scores


def match_tracklets(A, B, off, ppm):
    a = A[A.in_overlap].copy()
    b = B[B.in_overlap].copy()
    a["mf"] = a.frame_index + off
    b["mf"] = b.frame_index
    span = {}
    for drone, d, df in (("A", a, A), ("B", b, B)):
        mf = df.frame_index + (off if drone == "A" else 0)
        for tid, g in mf.groupby(df.tracker_id):
            span[(drone, tid)] = (int(g.min()), int(g.max()))
    a_by = dict(tuple(a[a.mf % MATCH_STEP == 0].groupby("mf")))
    b_by = dict(tuple(b[b.mf % MATCH_STEP == 0].groupby("mf")))
    close, both = {}, {}
    for f, ga in a_by.items():
        gb = b_by.get(f)
        if gb is None:
            continue
        pa, pb = ga[["u", "v"]].to_numpy(), gb[["u", "v"]].to_numpy()
        D = np.hypot(pa[:, None, 0] - pb[None, :, 0], pa[:, None, 1] - pb[None, :, 1]) / ppm
        ta, tb = ga.tracker_id.to_numpy(), gb.tracker_id.to_numpy()
        for i, j in zip(*np.nonzero(D < 2 * MATCH_DIST_M)):
            k = (int(ta[i]), int(tb[j]))
            both[k] = both.get(k, 0) + 1
            if D[i, j] < MATCH_DIST_M:
                close.setdefault(k, []).append(D[i, j])
    # common time in overlap per pair (denominator for the agreement fraction)
    a_ov = {t: set(g.mf[g.mf % MATCH_STEP == 0]) for t, g in a.groupby("tracker_id")}
    b_ov = {t: set(g.mf[g.mf % MATCH_STEP == 0]) for t, g in b.groupby("tracker_id")}
    cands = []
    for (ta, tb), ds in close.items():
        common = len(a_ov[ta] & b_ov[tb])
        n = len(ds)
        if n >= MIN_CLOSE and n / max(common, 1) >= MIN_CLOSE_FRAC:
            cands.append((n, -float(np.median(ds)), ta, tb))
    cands.sort(reverse=True)

    parent = {k: k for k in span}
    members = {k: [k] for k in span}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def conflict(g1, g2):
        for m1 in members[g1]:
            for m2 in members[g2]:
                if m1[0] == m2[0]:
                    s1, s2 = span[m1], span[m2]
                    if min(s1[1], s2[1]) - max(s1[0], s2[0]) > 5:
                        return True
        return False

    accepted, residuals = [], []
    for n, negmed, ta, tb in cands:
        r1, r2 = find(("A", ta)), find(("B", tb))
        if r1 == r2 or conflict(r1, r2):
            continue
        parent[r2] = r1
        members[r1] += members.pop(r2)
        accepted.append((ta, tb, n, -negmed))
        residuals.append(-negmed)
    groups = {}
    for k in span:
        groups.setdefault(find(k), []).append(k)
    return groups, accepted, span


# ----------------------------------------------------------------------------------- 4. fusion
def fuse(A, B, off, groups, span, ppm, canvas_h, fps):
    """One smoothed trajectory per global id. Returns (tracks, gid_of, meta)."""
    order = sorted(groups.values(), key=lambda m: (min(span[k][0] for k in m), m))
    gid_of = {}
    for gid, m in enumerate(order, start=1):
        for k in m:
            gid_of[k] = gid
    rows = []
    for drone, df in (("A", A), ("B", B)):
        d = df.copy()
        d["mf"] = d.frame_index + (off if drone == "A" else 0)
        d["gid"] = [gid_of[(drone, t)] for t in d.tracker_id]
        rows.append(d)
    allr = pd.concat(rows, ignore_index=True)
    allr["w"] = allr.edge_px
    out = []
    for gid, g in allr.groupby("gid"):
        cls = g.class_name.value_counts().idxmax()
        # remove the small residual A/B disagreement (~0.5 m: registration + vehicle height
        # parallax) so the fused position does not jump when one drone drops a frame
        ga, gb = g[g.drone == "A"].groupby("mf")[["u", "v"]].mean(), g[g.drone == "B"].groupby("mf")[["u", "v"]].mean()
        common = ga.index.intersection(gb.index)
        if len(common) >= 5:
            du, dv = (gb.loc[common] - ga.loc[common]).median()
            g = g.copy()
            isA = (g.drone == "A").to_numpy()
            g.loc[isA, "u"] += du
            g.loc[isA, "v"] += dv
        seen = g.groupby("mf").drone.agg(lambda s: "".join(sorted(set(s))))
        wsum = g.groupby("mf").w.sum()
        u = (g.u * g.w).groupby(g.mf).sum() / wsum
        v = (g.v * g.w).groupby(g.mf).sum() / wsum
        bw = g.groupby("mf").bw_m.median()
        bh = g.groupby("mf").bh_m.median()
        f = u.index.to_numpy()
        # split where the gap is too long to interpolate
        cuts = np.nonzero(np.diff(f) > MAX_INTERP_GAP)[0] + 1
        for seg in np.split(np.arange(len(f)), cuts):
            fs = f[seg]
            grid = np.arange(fs[0], fs[-1] + 1)
            x = np.interp(grid, fs, u.to_numpy()[seg]) / ppm
            y = (canvas_h - np.interp(grid, fs, v.to_numpy()[seg])) / ppm  # y up
            n = len(grid)
            if n >= 7:
                wp = min(15, n if n % 2 else n - 1)
                wd = min(31, n if n % 2 else n - 1)
                xs, ys = savgol_filter(x, wp, 2), savgol_filter(y, wp, 2)
                vx = savgol_filter(x, wd, 2, deriv=1) * fps
                vy = savgol_filter(y, wd, 2, deriv=1) * fps
                ax = savgol_filter(x, wd, 2, deriv=2) * fps ** 2
                ay = savgol_filter(y, wd, 2, deriv=2) * fps ** 2
            else:
                xs, ys = x, y
                vx = vy = ax = ay = np.zeros(n)
            spd = np.hypot(vx, vy)
            still = spd < STOP_SPEED_MS
            vx, vy = np.where(still, 0, vx), np.where(still, 0, vy)
            spd = np.where(still, 0, spd)
            hd = np.degrees(np.arctan2(vy, vx)) % 360
            hd = pd.Series(np.where(still, np.nan, hd)).ffill().bfill().fillna(0).to_numpy()
            sb = seen.reindex(grid).fillna("interp").to_numpy()
            out.append(pd.DataFrame(dict(
                trackId=gid, frame=grid, xCenter=xs, yCenter=ys, heading=hd,
                bboxW=np.interp(grid, fs, bw.to_numpy()[seg]), bboxH=np.interp(grid, fs, bh.to_numpy()[seg]),
                xVelocity=vx, yVelocity=vy, xAcceleration=ax, yAcceleration=ay,
                speed_kmh=spd * 3.6, cls=cls, seenBy=sb)))
    tr = pd.concat(out, ignore_index=True)
    # vehicle size from the axis-aligned box, only in frames where the vehicle points along an image
    # axis (a box around a diagonal / turning vehicle overstates both sides); median over the track
    c2 = np.cos(np.radians(tr.heading)) ** 2
    horiz, vert = c2 > 0.93, c2 < 0.07
    tr["_L"] = np.where(horiz, tr.bboxW, np.where(vert, tr.bboxH, np.nan))
    tr["_W"] = np.where(horiz, tr.bboxH, np.where(vert, tr.bboxW, np.nan))
    lw = tr.groupby("trackId")[["_L", "_W", "bboxW", "bboxH"]].median()
    fb_W = lw[["bboxW", "bboxH"]].min(axis=1)
    L = lw._L.fillna(lw[["bboxW", "bboxH"]].max(axis=1))
    Wd = lw._W.fillna(fb_W)
    tr["length"] = tr.trackId.map(np.maximum(L, Wd))
    tr["width"] = tr.trackId.map(np.minimum(L, Wd))
    tr = tr.drop(columns=["_L", "_W"])
    return tr, gid_of, allr


# ----------------------------------------------------------------------------------- 5. export
def export(rec, tr, allr, gid_of, span, accepted, meta, out, ppm, bg, A_stem, B_stem, A, B, off):
    rid = f"{rec:02d}"
    t = tr.copy()
    t.insert(0, "recordingId", rec)
    t.insert(3, "time_s", (t.frame / meta["fps"]).round(4))
    t = t.rename(columns={"cls": "class"})
    cols = ["recordingId", "trackId", "frame", "time_s", "xCenter", "yCenter", "heading", "width", "length",
            "xVelocity", "yVelocity", "xAcceleration", "yAcceleration", "speed_kmh", "class", "seenBy"]
    t = t[cols].sort_values(["frame", "trackId"])
    for c in ["xCenter", "yCenter", "width", "length", "xVelocity", "yVelocity", "xAcceleration", "yAcceleration"]:
        t[c] = t[c].round(3)
    t["heading"] = t.heading.round(1)
    t["speed_kmh"] = t.speed_kmh.round(1)
    t.to_csv(out / f"{rid}_tracks.csv", index=False)

    # tracksMeta
    m = []
    tids = {}
    for (drone, tid), gid in gid_of.items():
        tids.setdefault(gid, {"A": [], "B": []})[drone].append(int(tid))
    for gid, g in t.groupby("trackId"):
        step = np.hypot(np.diff(g.xCenter), np.diff(g.yCenter))
        seen = set("".join(g.seenBy.unique()).replace("interp", ""))
        m.append(dict(
            recordingId=rec, trackId=gid, **{"class": g["class"].iloc[0]},
            initialFrame=int(g.frame.min()), finalFrame=int(g.frame.max()), numFrames=len(g),
            width=g.width.iloc[0], length=g.length.iloc[0],
            traveledDistance=round(float(step.sum()), 2),
            meanSpeed_kmh=round(float(g.speed_kmh.mean()), 1), maxSpeed_kmh=round(float(g.speed_kmh.max()), 1),
            stationary=bool(g.speed_kmh.quantile(0.95) < 5),
            seenByA="A" in seen, seenByB="B" in seen,
            framesSeenByBoth=int((g.seenBy == "AB").sum()),
            A_tracker_ids=" ".join(map(str, sorted(tids[gid]["A"]))),
            B_tracker_ids=" ".join(map(str, sorted(tids[gid]["B"]))),
            startX=round(g.xCenter.iloc[0], 2), startY=round(g.yCenter.iloc[0], 2),
            endX=round(g.xCenter.iloc[-1], 2), endY=round(g.yCenter.iloc[-1], 2)))
    tm = pd.DataFrame(m)
    tm.to_csv(out / f"{rid}_tracksMeta.csv", index=False)

    # per-drone pixel CSVs: original schema + global_id etc.
    spd = t.set_index(["trackId", "frame"]).speed_kmh
    for drone, stem, df in (("A", A_stem, A), ("B", B_stem, B)):
        d = df.copy()
        d["global_id"] = [gid_of[(drone, x)] for x in d.tracker_id]
        d["drone"] = drone
        d["frame"] = d.frame_index + (off if drone == "A" else 0)
        idx = pd.MultiIndex.from_arrays([d.global_id, d.frame])
        d["speed"] = spd.reindex(idx).fillna(0).round().astype(int).to_numpy()
        tt = t.set_index(["trackId", "frame"])
        d["x_m"] = tt.xCenter.reindex(idx).to_numpy()
        d["y_m"] = tt.yCenter.reindex(idx).to_numpy()
        d["class_name"] = d.global_id.map(tm.set_index("trackId")["class"])
        d["class_id"] = d.class_name.map(CLASS_IDS)
        keep = ["x_min", "y_min", "x_max", "y_max", "class_id", "confidence", "tracker_id", "class_name",
                "frame_index", "speed", "global_id", "drone", "frame", "x_m", "y_m"]
        d[keep].sort_values(["frame_index", "tracker_id"]).to_csv(out / f"{rid}_{drone}_{stem}.csv", index=False)

    # background image (half resolution) and recording meta
    bg_scale = 0.5
    bg_small = cv2.resize(bg, None, fx=bg_scale, fy=bg_scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / f"{rid}_background.png"), bg_small)
    nb = tm["class"].value_counts()
    moving = tm[~tm.stationary]
    rm = dict(
        recordingId=rec, location="Stasinou street, Nicosia", date=meta["date"],
        startTime_local=meta["start_local"], frameRate=round(meta["fps"], 4),
        duration_s=round(float(t.frame.max() + 1) / meta["fps"], 2),
        numTracks=len(tm), numMovingTracks=len(moving),
        numCars=int(nb.get("car", 0)), numMotorcycles=int(nb.get("motorcycle", 0)),
        numTrucks=int(nb.get("truck", 0)), numBuses=int(nb.get("bus", 0)),
        numTracksSeenByBoth=int((tm.seenByA & tm.seenByB).sum()),
        numMovingTracksSeenByBoth=int((moving.seenByA & moving.seenByB).sum()),
        crossDroneLinks=len(accepted),
        crossDroneLinkMedianDist_m=round(float(np.median([x[3] for x in accepted])), 3) if accepted else None,
        videoA=A_stem + ".MP4", videoB=B_stem + ".MP4", frameOffsetA=int(off),
        meterPerPixel=round(1 / ppm, 5), orthoPxToMeter=round(1 / (ppm * bg_scale), 5),
        backgroundHeight_px=bg_small.shape[0])
    pd.DataFrame([rm]).to_csv(out / f"{rid}_recordingMeta.csv", index=False)
    return t, tm, rm


def plot_trajectories(t, tm, bg, ppm, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = 0.5
    img = cv2.cvtColor(cv2.resize(bg, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    colors = {"car": "#1f77b4", "motorcycle": "#ff7f0e", "truck": "#2ca02c", "bus": "#d62728"}
    fig, ax = plt.subplots(figsize=(W / 150, H / 150), dpi=150)
    ax.imshow(img, alpha=0.55)
    moving = set(tm.trackId[~tm.stationary])
    both = set(tm.trackId[tm.seenByA & tm.seenByB])
    for gid, g in t.groupby("trackId"):
        if gid not in moving:
            continue
        u = g.xCenter.to_numpy() * ppm * s
        v = H - g.yCenter.to_numpy() * ppm * s
        c = colors.get(g["class"].iloc[0], "k")
        ax.plot(u, v, color=c, lw=0.9 if gid in both else 0.6, alpha=0.8)
        ax.plot(u[-1], v[-1], marker=">", color=c, ms=2)
    for k, c in colors.items():
        ax.plot([], [], color=c, label=k)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------- 6. render
def ffmpeg_writer(path, w, h, fps):
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
         "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


def color_of(gid):
    rng = np.random.default_rng(gid * 7919)
    h = int(rng.integers(0, 180))
    c = cv2.cvtColor(np.uint8([[[h, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(x) for x in c)


def render(rec, a_vid, b_vid, reg, wf, t, A, B, gid_of, off, ppm, out, fps, label):
    rid = f"{rec:02d}"
    ma, mb = video_meta(a_vid), video_meta(b_vid)
    W4, H4 = ma["w"], ma["h"]
    s = 0.5
    ow, oh = int(W4 * s), int(H4 * s)
    cw, ch = wf["size"]
    ss = 1920 / cw
    sw, sh = 1920, int(round(ch * ss)) // 2 * 2
    canvas_px_h = ch
    # canvas positions of the fused trajectories (u right, v down) for trails
    t = t.copy()
    t["cu"] = t.xCenter * ppm
    t["cv"] = canvas_px_h - t.yCenter * ppm
    traj = {gid: (g.frame.to_numpy(), g[["cu", "cv"]].to_numpy(), g.speed_kmh.to_numpy(), g["class"].iloc[0])
            for gid, g in t.groupby("trackId")}
    dets = {}
    for drone, df in (("A", A), ("B", B)):
        d = df.assign(gid=[gid_of[(drone, x)] for x in df.tracker_id])
        dets[drone] = {f: g for f, g in d.groupby("frame_index")}
    stem = {"A": Path(a_vid).stem, "B": Path(b_vid).stem}
    wa = ffmpeg_writer(out / f"{rid}_A_{stem['A']}_annotated.mp4", ow, oh, fps)
    wb = ffmpeg_writer(out / f"{rid}_B_{stem['B']}_annotated.mp4", ow, oh, fps)
    wsx = ffmpeg_writer(out / f"{rid}_AB_stitched.mp4", sw, sh, fps)
    capA, capB = cv2.VideoCapture(str(a_vid)), cv2.VideoCapture(str(b_vid))
    S_half = np.diag([2.0, 2.0, 1.0])          # half-res frame px -> 4K px
    S_out = np.diag([ss, ss, 1.0])             # canvas -> stitched output
    m_first, m_last = min(0, off), max(mb["n"], ma["n"] + off) - 1
    fa_next = 0
    fb_next = 0
    blank = np.zeros((oh, ow, 3), np.uint8)

    def trail_pts(gid, mf):
        fr, uv, sp, _ = traj[gid]
        i1 = np.searchsorted(fr, mf, side="right")
        i0 = np.searchsorted(fr, mf - TRAIL_FRAMES)
        return uv[i0:i1], (sp[i1 - 1] if i1 > 0 else 0)

    for mf in range(m_first, m_last + 1):
        fa, fb = mf - off, mf
        frames = {}
        for drone, cap, fi, n in (("A", capA, fa, ma["n"]), ("B", capB, fb, mb["n"])):
            if 0 <= fi < n:
                ok, fr = cap.read()
                frames[drone] = cv2.resize(fr, (ow, oh), interpolation=cv2.INTER_AREA) if ok else None
        stitched = np.zeros((sh, sw, 3), np.uint8)
        mats = {}
        for drone, fi in (("A", fa), ("B", fb)):
            fr = frames.get(drone)
            if fr is None:
                continue
            Hc = video_to_canvas(reg, wf, stem[drone], [fi])[0]
            mats[drone] = Hc
            M = S_out @ Hc @ S_half
            warped = cv2.warpPerspective(fr, M, (sw, sh), flags=cv2.INTER_LINEAR)
            mask = cv2.warpPerspective(np.full(fr.shape[:2], 255, np.uint8), M, (sw, sh), flags=cv2.INTER_NEAREST)
            stitched[mask > 0] = warped[mask > 0]
        # per-drone annotation
        for drone, fi, writer in (("A", fa, wa), ("B", fb, wb)):
            fr = frames.get(drone)
            if fr is None:
                if 0 > fi or fi >= (ma["n"] if drone == "A" else mb["n"]):
                    continue
                fr = blank.copy()
            g = dets[drone].get(fi)
            if g is not None and drone in mats:
                Hinv = np.linalg.inv(mats[drone])
                for r in g.itertuples():
                    col = color_of(r.gid)
                    pts, sp = trail_pts(r.gid, mf)
                    if len(pts) > 1:
                        p = (apply_h(Hinv, pts) * s).astype(np.int32)
                        cv2.polylines(fr, [p], False, col, 2, cv2.LINE_AA)
                    p1 = (int(r.x_min * s), int(r.y_min * s))
                    p2 = (int(r.x_max * s), int(r.y_max * s))
                    cv2.rectangle(fr, p1, p2, col, 2)
                    txt = f"#{r.gid} {int(round(sp))}km/h"
                    cv2.putText(fr, txt, (p1[0], p1[1] - 5), 0, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(fr, txt, (p1[0], p1[1] - 5), 0, 0.5, col, 1, cv2.LINE_AA)
            hdr = f"{label}  drone {drone}  rec {rid}  frame {fi}  t={mf / fps:7.2f}s"
            cv2.putText(fr, hdr, (12, 34), 0, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(fr, hdr, (12, 34), 0, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            writer.stdin.write(fr.tobytes())
        # stitched annotation: fused positions + trails
        cv2.polylines(stitched, [(wf["overlap"] * ss).astype(np.int32)], True, (0, 255, 255), 1, cv2.LINE_AA)
        active = t.frame.to_numpy() == mf
        for r in t[active].itertuples():
            col = color_of(r.trackId)
            pts, sp = trail_pts(r.trackId, mf)
            if len(pts) > 1:
                cv2.polylines(stitched, [(pts * ss).astype(np.int32)], False, col, 2, cv2.LINE_AA)
            c = (int(r.cu * ss), int(r.cv * ss))
            hl, hw = r.length * ppm * ss / 2, r.width * ppm * ss / 2
            ang = -np.radians(r.heading)
            box = cv2.boxPoints(((c[0], c[1]), (2 * hl, 2 * hw), np.degrees(ang))).astype(np.int32)
            cv2.polylines(stitched, [box], True, col, 1, cv2.LINE_AA)
            txt = f"#{r.trackId}" + ("" if r.speed_kmh < 1 else f" {int(round(r.speed_kmh))}")
            cv2.putText(stitched, txt, (c[0] + 5, c[1] - 5), 0, 0.38, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(stitched, txt, (c[0] + 5, c[1] - 5), 0, 0.38, col, 1, cv2.LINE_AA)
        hdr = f"{label}  A+B stitched  rec {rid}  t={mf / fps:7.2f}s   (yellow: overlap)"
        cv2.putText(stitched, hdr, (12, 30), 0, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(stitched, hdr, (12, 30), 0, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        wsx.stdin.write(stitched.tobytes())
        if mf % 1000 == 0:
            print(f"  render rec {rid} master frame {mf}/{m_last}", flush=True)
    for w in (wa, wb, wsx):
        w.stdin.close()
        w.wait()
    capA.release()
    capB.release()


def build_background(pairs, reg, wf, wh):
    a, b = pairs[0]
    stem_a, stem_b = Path(a).stem, Path(b).stem
    # median of several frames per drone removes moving vehicles
    cw, ch = wf["size"]
    acc = {"A": [], "B": []}
    for drone, v, st in (("A", a, stem_a), ("B", b, stem_b)):
        n = video_meta(v)["n"]
        idx = list(np.linspace(0, n - 1, 9).astype(int))
        for i, fr in read_frames(v, idx).items():
            Hc = video_to_canvas(reg, wf, st, [i])[0]
            acc[drone].append(cv2.warpPerspective(fr, Hc, (cw, ch)))
    canv = np.zeros((ch, cw, 3), np.uint8)
    for drone in ("A", "B"):  # B painted last (it is the reference)
        med = np.median(np.stack(acc[drone]), axis=0).astype(np.uint8)
        m = med.sum(2) > 0
        canv[m] = med[m]
    return canv


# ------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a_dir", required=True)
    ap.add_argument("--b_dir", required=True)
    ap.add_argument("--raw_dir", required=True, help="drone_batch.py output with A/ and B/ subfolders")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--label", default="Stasinou st. 2026-12-09")
    ap.add_argument("--no_render", action="store_true")
    ap.add_argument("--only", type=int, nargs="*", help="recording numbers to process (1-based)")
    a = ap.parse_args()
    A_v = sorted(Path(a.a_dir).glob("*.MP4"))
    B_v = sorted(Path(a.b_dir).glob("*.MP4"))
    assert len(A_v) == len(B_v), "A and B need the same number of videos"
    pairs = list(zip(A_v, B_v))
    out, raw = Path(a.out_dir), Path(a.raw_dir)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)

    reg = register(pairs, work)
    wh = (video_meta(A_v[0])["w"], video_meta(A_v[0])["h"])
    wf = world_frame(reg, wh)
    sumB = json.loads((raw / "B" / "summary.json").read_text())
    sumA = json.loads((raw / "A" / "summary.json").read_text())
    ppm = float(np.median([v["px_per_m"] for v in sumB.values()]))   # B_ref px == canvas px
    print(f"canvas {wf['size']}, px_per_m {ppm:.2f} (B), A self-calibrated "
          f"{np.median([v['px_per_m'] for v in sumA.values()]):.2f} px/m in A pixels; "
          f"H_AB scale {np.sqrt(abs(np.linalg.det(np.array(reg['H_AB'])[:2, :2]))):.3f}", flush=True)
    bg_path = work / "background.png"
    if bg_path.exists():
        bg = cv2.imread(str(bg_path))
    else:
        bg = build_background(pairs, reg, wf, wh)
        cv2.imwrite(str(bg_path), bg)

    report = {}
    for rec, (av, bv) in enumerate(pairs, start=1):
        if a.only and rec not in a.only:
            continue
        sa, sb = av.stem, bv.stem
        meta = video_meta(bv)
        fps = meta["fps"]
        ta, tb = creation_time(av), creation_time(bv)
        off0 = round((ta - tb).total_seconds() * fps)
        A = load_drone(raw, "A", sa, reg, wf, ppm, wh)
        B = load_drone(raw, "B", sb, reg, wf, ppm, wh)
        off, scores = estimate_offset(A, B, off0, ppm)
        print(f"rec {rec}: creation-time offset {off0} fr, refined {off} fr "
              f"(hit rate {scores[off]:.1%} vs {scores.get(off0, float("nan")):.1%} at creation-time offset)", flush=True)
        groups, accepted, span = match_tracklets(A, B, off, ppm)
        tr, gid_of, allr = fuse(A, B, off, groups, span, ppm, wf["size"][1], fps)
        meta.update(date=tb.astimezone(LOCAL_TZ).date().isoformat(),
                    start_local=tb.astimezone(LOCAL_TZ).strftime("%H:%M:%S"))
        t, tm, rm = export(rec, tr, allr, gid_of, span, accepted, meta, out, ppm, bg, sa, sb, A, B, off)
        plot_trajectories(t, tm, bg, ppm, out / f"{rec:02d}_trajectories.png",
                          f"{a.label}  recording {rec:02d}  ({rm['startTime_local']}, {rm['duration_s']:.0f} s)"
                          f"  moving vehicles: {rm['numMovingTracks']}  thick = seen by both drones")
        pd.DataFrame(accepted, columns=["A_tracker_id", "B_tracker_id", "frames_agree", "median_dist_m"]) \
            .to_csv(work / f"{rec:02d}_links.csv", index=False)
        report[rec] = dict(rm, offset_scores={int(k): round(v, 3) for k, v in scores.items()})
        print(json.dumps({k: v for k, v in rm.items()}, indent=1), flush=True)
        if not a.no_render:
            t2 = t.rename(columns={"class": "class"})
            render(rec, av, bv, reg, wf, t2, A, B, gid_of, off, ppm, out, fps, a.label)
    old = json.loads((work / "report.json").read_text()) if (work / "report.json").exists() else {}
    old.update({str(k): v for k, v in report.items()})
    (work / "report.json").write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
