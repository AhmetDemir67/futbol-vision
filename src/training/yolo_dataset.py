"""
Doğrulanmış top etiketlerinden YOLO ince ayar veri seti (data/yolo_dataset, git'e girmez).

Kare 1920x1080, top 4-15 px: tüm kareyi 640'a küçültmek topu yok eder. Bu yüzden TAM ÇÖZÜNÜRLÜKTE 640x640 parçalar
kesilir (çıkarımda model tüm kareye imgsz=1920 ile bakar -> top aynı piksel boyutunda kalır):
  - pozitif: topu içeren parça; top parçanın içinde rastgele bir yerde (hep ortada olursa model "top ortadadır" öğrenir)
  - zor negatif: hazır modelin yanlış "top" dediği yerleri (gözle reddedilen izler: tavan lambası, site logosu, pano,
    kale direği) içeren parça; bu yerler saha dışında olduğundan parçada etiketsiz gerçek top kalma riski küçük
  - arka plan: topu içermeyen rastgele parça (oyuncular, çizgiler); "belirsiz" izler hiçbir yerde kullanılmaz
Doğrulama ayrımı VİDEO bazında: bir video hiç eğitime girmez (aynı maçtan ardışık kareler sızmasın).

    python -m src.training.yolo_dataset --dogrulama halisaha_veri3,halisaha_gol4
"""
from __future__ import annotations

import argparse
import shutil

import cv2
import numpy as np
import pandas as pd

import config
from src.training.ball_tracks import GRID_DIR, LABEL_DIR, VIDEO_DIR

DS = config.ROOT_DIR / "data" / "yolo_dataset"
T = 640


def _tile_origin(cx, cy, W, H, rng, margin=24):
    x0 = int(np.clip(cx - rng.uniform(margin, T - margin), 0, W - T))
    y0 = int(np.clip(cy - rng.uniform(margin, T - margin), 0, H - T))
    return x0, y0


def _yolo_line(x, y, d, x0, y0):
    s = max(d, 6.0) + 2                                           # kutu: top çapı + 1 px pay
    return f"0 {(x - x0) / T:.6f} {(y - y0) / T:.6f} {s / T:.6f} {s / T:.6f}"


def build(labels: pd.DataFrame, negatives: pd.DataFrame, val_videos: set[str], stride: int = 2,
          neg_per_frame: float = 0.5, seed: int = 0, max_per_track: int = 40) -> dict:
    rng = np.random.default_rng(seed)
    if DS.exists():
        shutil.rmtree(DS)
    for sp in ("train", "val"):
        (DS / "images" / sp).mkdir(parents=True); (DS / "labels" / sp).mkdir(parents=True)
    stats = {"train": [0, 0, 0], "val": [0, 0, 0]}                # parça, top, negatif
    for v in sorted(set(labels.video) | set(negatives.video)):
        g = labels[labels.video == v]
        sp = "val" if v in val_videos else "train"
        cap = cv2.VideoCapture(str(VIDEO_DIR / f"{v}.mp4"))
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # iz başına en çok max_per_track kare (yerde duran yedek top yüzlerce aynı kare üretiyor)
        frames = set() if g.empty else sorted({int(f) for _, t in g.groupby("iz_id")
                         for f in np.unique(t.frame.to_numpy()[::stride])[
                             np.unique(np.linspace(0, len(np.unique(t.frame.to_numpy()[::stride])) - 1,
                                                   max_per_track).round().astype(int))]})
        neg_v = negatives[negatives.video == v]
        # zor negatif kareleri: reddedilen her izden en çok 15 kare (lamba, logo, direk, pano: sahada değil)
        negf = {}
        for _, t in neg_v.groupby("iz_id"):
            for r in t.iloc[np.unique(np.linspace(0, len(t) - 1, 15).round().astype(int))].itertuples():
                negf.setdefault(int(r.frame), []).append((r.x, r.y))
        for f in sorted(set(frames) | set(negf)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, im = cap.read()
            if not ok:
                continue
            balls = g[g.frame == f][["x", "y", "d"]].to_numpy()
            tiles = []
            if f in frames:
                bx, by, _ = balls[0]
                tiles.append((_tile_origin(bx, by, W, H, rng), "p"))
                if rng.random() < neg_per_frame:                    # rastgele arka plan parçası (oyuncu, çizgi, kale)
                    for _ in range(10):
                        o = (int(rng.integers(0, W - T + 1)), int(rng.integers(0, H - T + 1)))
                        if not (o[0] <= bx < o[0] + T and o[1] <= by < o[1] + T):
                            tiles.append((o, "b")); break
            for x, y in negf.get(f, []):
                tiles.append((_tile_origin(x, y, W, H, rng), "n"))
            for k, ((x0, y0), kind) in enumerate(tiles):
                lines = [_yolo_line(x, y, d, x0, y0) for x, y, d in balls
                         if x0 + 2 <= x <= x0 + T - 2 and y0 + 2 <= y <= y0 + T - 2]
                name = f"{v}_{f:05d}_{kind}{k}"
                cv2.imwrite(str(DS / "images" / sp / f"{name}.jpg"), im[y0:y0 + T, x0:x0 + T],
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                (DS / "labels" / sp / f"{name}.txt").write_text("\n".join(lines))
                stats[sp][0] += 1; stats[sp][1] += len(lines); stats[sp][2] += kind != "p"
        cap.release()
    (DS / "data.yaml").write_text(f"path: {DS.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: top\n")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dogrulama", default="halisaha_veri3,halisaha_gol4")
    ap.add_argument("--tag", default="iz1")
    ap.add_argument("--adim", type=int, default=2, help="her kaçıncı etiketli kare")
    a = ap.parse_args()
    lab = pd.concat([pd.read_csv(f) for f in sorted(LABEL_DIR.glob("halisaha_top_dogrulanmis_*.csv"))], ignore_index=True)
    p = pd.concat([pd.read_csv(f) for f in sorted(GRID_DIR.glob("*_havuz.csv")) if not f.name.startswith("havuz")], ignore_index=True)
    k = pd.concat([pd.read_csv(f) for f in sorted(GRID_DIR.glob("*_izler.csv"))], ignore_index=True)
    neg = p[p.iz_id.isin(set(k.iz_id[k.karar == "degil"]))]        # yalnız kesin yanlışlar zor negatif
    print(build(lab, neg, set(a.dogrulama.split(",")), a.adim))


if __name__ == "__main__":
    main()
