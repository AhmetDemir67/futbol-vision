"""
Top etiketlerini İZ (kısa yörünge) bazında doğrulama.

Hazır YOLO'nun top tespitleri tek tek kontrol edilince yüzlerce kesit çıkıyor ve çoğu aynı yanlışın tekrarı (tavandaki
sarı lamba, çizgi parçası: aynı yerde yüzlerce kare). Bu yüzden tespitler önce kısa izlere bağlanır (ardışık karelerde
yakın konum), sonra her iz için iz boyunca eşit aralıklı birkaç kesit gösterilir ve iz bir bütün olarak "top / değil"
diye işaretlenir. Kabul edilen izlerdeki kısa boşluklar (<= 3 kare) doğrusal ara değerle doldurulur: bunlar tam da
hazır modelin kaçırdığı, ince ayarla öğrenilmesi gereken karelerdir.

    python -m src.training.ball_tracks izgara --tag iz1
    python -m src.training.ball_tracks kaydet --tag iz1 --ok 0,3,5-9
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import config
from src.training.ball_labels import GRID_DIR, parse_ids

VIDEO_DIR = config.ROOT_DIR / "data" / "yeni_veri"
LABEL_DIR = config.ROOT_DIR / "data" / "labels"
CROP, TILE, PER_TRACK, ROWS = 200, 150, 4, 5       # her satırda 2 iz x 4 kesit (geniş bağlam: hızlı top bulanık)


def link(dets: pd.DataFrame, max_gap: int = 5, base_px: float = 30, per_frame_px: float = 45) -> pd.DataFrame:
    """frame,x,y,d,conf -> aynı tablo + iz sütunu. Açgözlü bağlama: en yakın etkin ize (boşluk <= max_gap kare)."""
    dets = dets.sort_values(["frame", "conf"], ascending=[True, False]).reset_index(drop=True)
    tid = np.full(len(dets), -1)
    active: list[list] = []                          # [iz, son_kare, x, y]
    nxt = 0
    for f, g in dets.groupby("frame", sort=True):
        active = [a for a in active if f - a[1] <= max_gap]
        used = set()
        for i, r in zip(g.index, g.itertuples()):
            best, bd = None, None
            for a in active:
                if a[0] in used:
                    continue
                d = np.hypot(r.x - a[2], r.y - a[3])
                if d <= base_px + per_frame_px * (f - a[1]) and (bd is None or d < bd):
                    best, bd = a, d
            if best is None:
                best = [nxt, f, r.x, r.y]; active.append(best); nxt += 1
            tid[i] = best[0]; used.add(best[0])
            best[1:] = [f, r.x, r.y]
    return dets.assign(iz=tid)


def build_pool(videos, yolo_conf: float = 0.10) -> pd.DataFrame:
    from src.detection.yolo_detector import BALL, cache_path
    out = []
    for v in videos:
        p = cache_path(VIDEO_DIR / f"{v}.mp4", "models/yolo11x.pt")
        if not p.exists():
            continue
        y = pd.read_csv(p)
        y = y[(y.cls == BALL) & (y.conf >= yolo_conf)]
        d = pd.DataFrame({"frame": y.frame, "x": (y.x1 + y.x2) / 2, "y": (y.y1 + y.y2) / 2,
                          "d": np.maximum(y.x2 - y.x1, y.y2 - y.y1), "conf": y.conf})
        d = link(d)
        d.insert(0, "video", v)
        out.append(d)
    p = pd.concat(out, ignore_index=True)
    p["iz_id"] = p.video + ":" + p.iz.astype(str)
    return p


def summary(p: pd.DataFrame) -> pd.DataFrame:
    s = p.groupby("iz_id").agg(video=("video", "first"), n=("frame", "size"), f0=("frame", "min"), f1=("frame", "max"),
                               x0=("x", "first"), y0=("y", "first"), sx=("x", "std"), sy=("y", "std"),
                               conf=("conf", "median")).reset_index()
    s["hareket"] = np.hypot(s.sx.fillna(0), s.sy.fillna(0))
    return s.sort_values(["video", "f0"]).reset_index(drop=True)


def _read_frames(video, frames) -> dict:
    """İstenen kareleri sırayla okur (her kesit için ayrı arama çok yavaş)."""
    want, out = set(int(f) for f in frames), {}
    cap = cv2.VideoCapture(str(VIDEO_DIR / f"{video}.mp4"))
    f, last = 0, max(want)
    while f <= last:
        if f in want:
            ok, im = cap.read(); out[f] = im
        else:
            ok = cap.grab()
        if not ok:
            break
        f += 1
    return out


def _crop(im, x, y, d):
    h = CROP // 2
    pad = cv2.copyMakeBorder(im, h, h, h, h, cv2.BORDER_CONSTANT)
    c = cv2.resize(pad[int(y):int(y) + CROP, int(x):int(x) + CROP], (TILE, TILE), interpolation=cv2.INTER_CUBIC)
    cv2.circle(c, (TILE // 2, TILE // 2), max(8, int(d * TILE / CROP / 2) + 5), (0, 255, 255), 1)
    return c


def grids(p: pd.DataFrame, s: pd.DataFrame, tag: str) -> list[Path]:
    picks = {}
    for k, t in s.iterrows():
        g = p[p.iz_id == t.iz_id].sort_values("frame")
        picks[k] = g.iloc[np.unique(np.linspace(0, len(g) - 1, PER_TRACK).round().astype(int))]
    ims = {}
    for v in s.video.unique():
        fr = pd.concat([picks[k] for k in s.index[s.video == v]]).frame
        ims[v] = _read_frames(v, fr)
    blocks = []
    for k, t in s.iterrows():
        tiles = [_crop(ims[t.video][int(r.frame)], r.x, r.y, r.d) for r in picks[k].itertuples()]
        tiles += [np.zeros_like(tiles[0])] * (PER_TRACK - len(tiles))
        b = np.hstack(tiles)
        cv2.rectangle(b, (0, 0), (b.shape[1] - 1, b.shape[0] - 1), (255, 255, 255), 1)
        cv2.putText(b, f"{k}  n={t.n}", (3, 15), 0, 0.5, (0, 0, 255), 2)
        blocks.append(b)
    out = []
    per_img = ROWS * 2
    GRID_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(blocks), per_img):
        part = blocks[i:i + per_img]
        part += [np.zeros_like(blocks[0])] * (per_img - len(part))
        img = np.vstack([np.hstack(part[r:r + 2]) for r in range(0, per_img, 2)])
        path = GRID_DIR / f"{tag}_{i // per_img:02d}.jpg"
        cv2.imwrite(str(path), img); out.append(path)
    return out


def accepted_labels(p: pd.DataFrame, s: pd.DataFrame, ok: set[int], fill_gap: int = 3) -> pd.DataFrame:
    """Kabul edilen izlerin kareleri + kısa boşlukların doğrusal ara değeri."""
    rows = []
    for k in sorted(ok):
        t = s.loc[k]
        g = p[p.iz_id == t.iz_id].sort_values("conf", ascending=False).drop_duplicates("frame").sort_values("frame")
        prev = None
        for r in g.itertuples():
            if prev is not None and 1 < r.frame - prev.frame <= fill_gap + 1:
                for f in range(prev.frame + 1, r.frame):
                    a = (f - prev.frame) / (r.frame - prev.frame)
                    rows.append((t.video, f, prev.x + a * (r.x - prev.x), prev.y + a * (r.y - prev.y),
                                 prev.d + a * (r.d - prev.d), "ara_deger", t.iz_id))
            rows.append((t.video, int(r.frame), r.x, r.y, r.d, "yolo_hazir", t.iz_id))
            prev = r
    return pd.DataFrame(rows, columns=["video", "frame", "x", "y", "d", "kaynak", "iz_id"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("islem", choices=["izgara", "kaydet"])
    ap.add_argument("--tag", default="iz1")
    ap.add_argument("--videolar", default="gol4,gol5,gol6,gol7,veri1,veri2,veri3,kamera1,kamera2")
    ap.add_argument("--ok", default="", help="top olan izler")
    ap.add_argument("--belirsiz", default="", help="karar verilemeyen izler (ne pozitif ne zor negatif olur)")
    a = ap.parse_args()
    pp, sp = GRID_DIR / f"{a.tag}_havuz.csv", GRID_DIR / f"{a.tag}_izler.csv"
    if a.islem == "izgara":
        p = build_pool([f"halisaha_{v}" for v in a.videolar.split(",")])
        s = summary(p)
        p.to_csv(pp, index=False); s.to_csv(sp)
        print(f"{len(p)} tespit, {len(s)} iz ({(s.n >= 3).sum()} tanesi >= 3 kare)")
        for g in grids(p, s, a.tag):
            print(g)
    else:
        p, s = pd.read_csv(pp), pd.read_csv(sp, index_col=0)
        ok, unsure = set(parse_ids(a.ok)), set(parse_ids(a.belirsiz))
        lab = accepted_labels(p, s, ok)
        s["karar"] = ["top" if k in ok else "belirsiz" if k in unsure else "degil" for k in s.index]
        s.to_csv(sp)
        print(s.karar.value_counts().to_dict(), "| tespit:", s.groupby("karar").n.sum().to_dict())
        out = LABEL_DIR / f"halisaha_top_dogrulanmis_{a.tag}.csv"
        lab.to_csv(out, index=False)
        print(f"{len(parse_ids(a.ok))} iz kabul / {len(s)} -> {len(lab)} etiket "
              f"({(lab.kaynak == 'ara_deger').sum()} ara değer) -> {out}")
        print(lab.groupby("video").size().to_dict())


if __name__ == "__main__":
    main()
