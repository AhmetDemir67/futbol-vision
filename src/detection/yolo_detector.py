"""
Derin öğrenme ile tespit (isteğe bağlı modül): Ultralytics YOLO, NVIDIA GPU üzerinde.

Klasik sistemin YERİNE değil, YANINDA kullanılır. Ayar: kamera profili BALL_DETECTOR = "klasik" | "yolo". "klasik"
seçiliyken bu dosya hiç içe aktarılmaz ve sistem önceki haliyle birebir çalışır (geri dönüş = ayar ya da git ae0c3fd).
"yolo" seçiliyken top ADAYLARI ince ayarlı modelden gelir; adayların süzülmesi, DP ile yol seçimi, Kalman, olaylar
aynı klasik zincirdir (model yalnızca "bu karede top nerede olabilir" sorusunu daha iyi cevaplar).

Neden: halı saha ekran kaydında top 2-4 px, iki kez sıkıştırılmış; klasik top adayları (beyaz, küçük, yuvarlak, hareketli
leke) çim parıltısı / kale ağı / duvar dibiyle karışıyor. Hazır COCO modeli (sınıf 0 insan, 32 top) insanları çok iyi
buluyor, topu ise bu kayıtta zayıf buluyor -> model bu sahanın kendi görüntüleriyle ince ayarlanır (bkz. yolo_train).

Çıktı her video için önbelleğe yazılır: data/output/cache/yolo_<video>_<model>.csv
  frame, cls (0 insan / 32 top), conf, x1, y1, x2, y2   (tam çözünürlük piksel)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config

PERSON, BALL = 0, 32


def cache_path(video, weights: str) -> Path:
    return config.OUTPUT_DIR / "cache" / f"yolo_{Path(video).stem}_{Path(weights).stem}.csv"


def run_video(video, weights: str = "models/yolo11x.pt", imgsz: int = 1920, conf: float = 0.05,
              classes=(PERSON, BALL), batch: int = 2, use_cache: bool = True, progress: bool = True) -> pd.DataFrame:
    """Videonun her karesinde YOLO; tespitler (düşük eşikle, sonra süzülür) önbelleğe."""
    path = cache_path(video, weights)
    if use_cache and path.exists():
        return pd.read_csv(path)
    import cv2
    from ultralytics import YOLO

    model = YOLO(str(config.ROOT_DIR / weights) if not Path(weights).is_absolute() else weights)
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows, buf, idx = [], [], []

    def flush():
        for f, r in zip(idx, model.predict(buf, imgsz=imgsz, conf=conf, classes=list(classes), verbose=False, half=True)):
            b = r.boxes
            for c, s, xy in zip(b.cls.cpu().numpy(), b.conf.cpu().numpy(), b.xyxy.cpu().numpy()):
                rows.append((f, int(c), float(s), *map(float, xy)))
        buf.clear(); idx.clear()

    f = 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        buf.append(im); idx.append(f); f += 1
        if len(buf) == batch:
            flush()
            if progress and f % 500 < batch:
                print(f"  yolo: kare {f}/{n}", flush=True)
    if buf:
        flush()
    cap.release()
    df = pd.DataFrame(rows, columns=["frame", "cls", "conf", "x1", "y1", "x2", "y2"])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def available(source) -> str | None:
    """Model kullanılabiliyor mu? Değilse nedeni (None = evet). Önbellek varsa GPU / kütüphane gerekmez."""
    w = source.camera.get("BALL_YOLO_WEIGHTS")
    if cache_path(source.video, w).exists():
        return None
    if not (config.ROOT_DIR / w).exists():
        return f"{w} bulunamadı"
    try:
        import torch
        import ultralytics  # noqa: F401
    except ImportError:
        return "ultralytics / torch kurulu değil (requirements-yolo.txt)"
    if not torch.cuda.is_available():
        return "NVIDIA GPU (CUDA) yok"
    return None


def ball_candidates(source, weights: str | None = None, conf: float | None = None) -> dict:
    """İnce ayarlı top modelinin tespitleri -> klasik takip zincirinin beklediği {kare: [BallCandidate]} biçimi.

    Puan = model güveni (0..1). Klasik adaylar 6 ipucunun ağırlıklı ortalamasıdır; burada aynı rolü model güveni
    oynar. Çap = kutunun büyük kenarı."""
    from src.detection.ball_detector import BallCandidate
    weights = weights or source.camera.get("BALL_YOLO_WEIGHTS")
    conf = source.camera.get("BALL_YOLO_CONF") if conf is None else conf
    df = run_video(source.video, weights, imgsz=1920, conf=0.05, classes=(0,), batch=4)
    df = df[df.conf >= conf]
    fmask = source.field_model().field_mask()
    H, W = fmask.shape[:2]
    out: dict[int, list] = {i: [] for i in range(source.info.frame_count)}
    for r in df.itertuples(index=False):
        cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
        on = bool(fmask[min(H - 1, max(0, int(cy))), min(W - 1, max(0, int(cx)))])
        if int(r.frame) in out:
            out[int(r.frame)].append(BallCandidate(cx, cy, max(r.x2 - r.x1, r.y2 - r.y1), float(r.conf), True, on,
                                                   {"yolo": float(r.conf)}))
    for cs in out.values():
        cs.sort(key=lambda c: c.score, reverse=True)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Videoda YOLO tespiti (önbelleğe)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", default="models/yolo11x.pt")
    ap.add_argument("--imgsz", type=int, default=1920)
    a = ap.parse_args()
    d = run_video(a.video, a.model, a.imgsz)
    print(d.groupby("cls").size().to_dict())
