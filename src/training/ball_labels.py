"""
Halı saha için top etiketleri: aday havuzu -> numaralı kesit ızgaraları -> gözle doğrulama -> etiket dosyası.

Ekran kaydında top tek karede gözle zor seçiliyor (kullanıcı tıklayarak etiketleyemedi). Bunun yerine adaylar iki
kaynaktan toplanır ve her biri büyütülmüş 64 x 64 px kesit olarak gösterilir; kesitte topu görmek tüm kareden
kolaydır:
  - klasik takibin "görüldü" dediği konumlar (yörünge doğrulamalı top takibi)
  - hazır YOLO modelinin top tespitleri (güven >= eşik)
Doğrulananlar data/labels/<video>_top_dogrulanmis.csv: frame, x, y, d (tam çözünürlük px; d = kutu çapı).

    python -m src.training.ball_labels izgara --video data/yeni_veri/halisaha_kamera2.mp4 --n 240
    python -m src.training.ball_labels kaydet --video ... --ok 0,3,5-9,...
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import config

GRID_DIR = config.OUTPUT_DIR / "etiket_izgaralari"
CROP, TILE, COLS = 64, 128, 8


def _expected_d(video) -> callable:
    from src.preprocessing.video_source import VideoSource
    fm = VideoSource(video).field_model()
    return lambda xy: np.nan_to_num(fm.image_px_per_m(np.asarray(xy, float).reshape(-1, 2)) * 0.22, nan=8.0)


def pool(video, yolo_conf: float = 0.2, classical_csv: Path | None = None) -> pd.DataFrame:
    """Aday havuzu: frame, x, y, d, kaynak. Aynı karede 6 px'ten yakın adaylar birleşir (YOLO'nunki kalır)."""
    from src.detection.yolo_detector import BALL, cache_path
    rows = []
    yp = cache_path(video, "models/yolo11x.pt")
    if yp.exists():
        y = pd.read_csv(yp)
        y = y[(y.cls == BALL) & (y.conf >= yolo_conf)]
        for r in y.itertuples():
            rows.append((int(r.frame), (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2, max(r.x2 - r.x1, r.y2 - r.y1), "yolo"))
    if classical_csv and Path(classical_csv).exists():
        exp = _expected_d(video)
        c = pd.read_csv(classical_csv)
        c = c[c.status == "detected"]
        d = exp(c[["x", "y"]].to_numpy()) * 1.3
        for r, dd in zip(c.itertuples(), d):
            rows.append((int(r.frame), float(r.x), float(r.y), float(dd), "klasik"))
    p = pd.DataFrame(rows, columns=["frame", "x", "y", "d", "kaynak"])
    p = p.sort_values(["frame", "kaynak"], ascending=[True, False])
    keep = []
    for f, g in p.groupby("frame"):
        taken = []
        for r in g.itertuples():
            if all(np.hypot(r.x - a, r.y - b) > 6 for a, b in taken):
                taken.append((r.x, r.y)); keep.append(r.Index)
    return p.loc[keep].reset_index(drop=True)


def grids(video, sample: pd.DataFrame, tag: str) -> list[Path]:
    """Numaralı kesit ızgaraları (48 kesit / görsel)."""
    GRID_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    tiles = []
    for i, r in enumerate(sample.itertuples()):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame)); ok, im = cap.read()
        h = CROP // 2
        pad = cv2.copyMakeBorder(im, h, h, h, h, cv2.BORDER_CONSTANT)
        c = cv2.resize(pad[int(r.y):int(r.y) + CROP, int(r.x):int(r.x) + CROP], (TILE, TILE), interpolation=cv2.INTER_CUBIC)
        cv2.circle(c, (TILE // 2, TILE // 2), max(10, int(r.d * TILE / CROP / 2) + 6), (0, 255, 255), 1)
        cv2.putText(c, str(i), (3, 14), 0, 0.45, (0, 0, 255), 1)
        tiles.append(c)
    out = []
    for g in range(0, len(tiles), 48):
        part = tiles[g:g + 48]
        part += [np.zeros_like(tiles[0])] * (48 - len(part))
        img = np.vstack([np.hstack(part[r:r + COLS]) for r in range(0, 48, COLS)])
        p = GRID_DIR / f"{tag}_{g // 48:02d}.jpg"
        cv2.imwrite(str(p), img); out.append(p)
    return out


def parse_ids(s: str) -> list[int]:
    out = []
    for part in filter(None, s.replace(" ", "").split(",")):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("islem", choices=["izgara", "kaydet"])
    ap.add_argument("--video", required=True)
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--klasik", default=None, help="klasik takip çıktısı (frame,x,y,status) csv")
    ap.add_argument("--ok", default="", help="top olan kesit numaraları: 0,3,5-9")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    stem = Path(a.video).stem
    sample_path = GRID_DIR / f"{stem}_ornek.csv"
    if a.islem == "izgara":
        p = pool(a.video, classical_csv=a.klasik)
        rng = np.random.default_rng(a.seed)
        s = p.iloc[np.sort(rng.choice(len(p), min(a.n, len(p)), replace=False))].reset_index(drop=True)
        GRID_DIR.mkdir(parents=True, exist_ok=True)
        s.to_csv(sample_path, index=False)
        print("havuz", len(p), p.kaynak.value_counts().to_dict(), "-> örnek", len(s))
        for g in grids(a.video, s, stem):
            print(g)
    else:
        s = pd.read_csv(sample_path)
        ok = set(parse_ids(a.ok))
        lab = s[s.index.isin(ok)][["frame", "x", "y", "d", "kaynak"]]
        out = config.ROOT_DIR / "data" / "labels" / f"{stem}_top_dogrulanmis.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            lab = pd.concat([pd.read_csv(out), lab]).drop_duplicates(["frame", "x", "y"])
        lab.to_csv(out, index=False)
        print(f"{len(ok)} doğrulandı / {len(s)} örnek -> {out} (toplam {len(lab)})")


if __name__ == "__main__":
    main()
