"""
YOLO'yu halı saha topuna ince ayarla (transfer öğrenme).

Başlangıç: COCO'da eğitilmiş yolo11m (genel "sports ball" bilgisi var). Halı saha parçalarıyla (data/yolo_dataset,
640x640, tam çözünürlük) tek sınıf "top" için eğitilir. Bir "epok" = eğitim setindeki tüm parçaların modele bir kez
gösterilmesi; her epok sonunda ayrılmış doğrulama videolarında (eğitimde hiç görülmemiş kameralar) ölçülür, en iyi
epokun ağırlıkları saklanır (erken durma kapalı: tüm epoklar koşar).

Ölçek bozulmasın diye büyütme/küçültme artırması sınırlı (scale 0.3): çıkarımda tüm kareye imgsz=1920 ile bakılır,
yani top eğitimdeki piksel boyutuyla görünür.

    python -m src.training.yolo_train --epok 60
Çıktı: runs/top/<ad>/weights/best.pt -> models/top_halisaha.pt
"""
from __future__ import annotations

import argparse
import shutil

import config

DS = config.ROOT_DIR / "data" / "yolo_dataset" / "data.yaml"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11m.pt")
    ap.add_argument("--epok", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ad", default="top_v1")
    a = ap.parse_args()
    from ultralytics import YOLO
    m = YOLO(str(config.ROOT_DIR / "models" / a.model))
    m.train(data=str(DS), epochs=a.epok, imgsz=640, batch=a.batch, patience=a.epok, workers=4,
            project=str(config.ROOT_DIR / "runs" / "top"), name=a.ad, exist_ok=True, seed=0, deterministic=True,
            scale=0.3, degrees=0, translate=0.1, fliplr=0.5, mosaic=1.0, close_mosaic=10,
            hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, plots=True, verbose=False)
    best = config.ROOT_DIR / "runs" / "top" / a.ad / "weights" / "best.pt"
    shutil.copy(best, config.ROOT_DIR / "models" / f"{a.ad}.pt")
    print("kaydedildi:", config.ROOT_DIR / "models" / f"{a.ad}.pt")


if __name__ == "__main__":
    main()
