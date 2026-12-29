"""
Sabit kamera için medyan arka plan modeli.

Kamera hareket etmediği için videodan eşit aralıklarla alınan N karenin
piksel bazında medyanı "boş saha" görüntüsünü verir: oyuncular ve top sürekli
yer değiştirdiğinden herhangi bir pikselde çoğu zaman görünmezler ve medyan
tarafından elenirler. Saha çizgileri, kaleler, tabelalar gibi sabit yapılar
ise arka planda kalır.

Kare - arka plan farkı, sadece hareketli nesneleri (oyuncu, top) bırakır.
Drone gibi hareket eden kameralarda kareler önce sabitlenir (VideoSource).
Model video + ölçek başına bir kez hesaplanıp data/calibration/ altına
önbelleğe alınır.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import config
from src.preprocessing.frame_utils import save_frame


def _sample_frames(source, num_samples: int) -> np.ndarray:
    step = max(1, source.info.frame_count // num_samples)
    return np.stack([f for _, f in source.frames(step=step)][:num_samples])


def compute_median_background(source, num_samples: int = 60) -> np.ndarray:
    """source: VideoSource — kareler kameraya göre ölçeklenmiş ve (drone ise) sabitlenmiş."""
    return np.median(_sample_frames(source, num_samples), axis=0).astype(np.uint8)


def compute_noise(source, background: np.ndarray, num_samples: int = 60) -> np.ndarray:
    """
    Piksel başına "olağan fark": örnek karelerin arka plandan farkının (kanalların en büyüğü) ortancası.
    Sıkıştırılmış / ekran kaydı videolarda yüksek kontrastlı dokular (kale ağı örgüsü, çatı iskeleti, sentetik
    çim parıltısı) her karede titrer; sabit eşikle "hareketli" sayılıp binlerce sahte top adayı üretiyordu
    (halı saha kamera 1: karede ~1850 leke, adayların %49'u yakın kalenin ağında). Oyuncu bir pikselde
    örneklerin yarısından azında bulunduğundan ortanca onu görmez.
    """
    frames = _sample_frames(source, num_samples)
    d = np.stack([cv2.absdiff(f, background).max(axis=2) for f in frames])
    return np.median(d, axis=0).astype(np.uint8)


def _cache_path(source) -> Path:
    return config.CALIBRATION_DIR / f"background_{source.video.stem}_s{source.scale:g}.png"


def load_or_compute_background(source, num_samples: int = 60) -> np.ndarray:
    path = _cache_path(source)
    if path.exists():
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            return img
    bg = compute_median_background(source, num_samples)
    save_frame(bg, path)
    return bg


def _noise_path(source) -> Path:
    return config.CALIBRATION_DIR / f"noise_{source.video.stem}_s{source.scale:g}.png"


def load_or_compute_noise(source, num_samples: int = 60) -> np.ndarray:
    path = _noise_path(source)
    if path.exists():
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            return img
    noise = compute_noise(source, load_or_compute_background(source, num_samples), num_samples)
    save_frame(noise, path)
    return noise


def motion_threshold(base, noise: np.ndarray | None, k: float | None):
    """Hareket eşiği: sabit eşik, gürültü haritası verilmişse piksel başına max(eşik, k x olağan fark)."""
    if noise is None or not k:
        return base
    return np.maximum(base, k * noise.astype(np.float32))


def foreground_diff(frame: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Kanallar arası en büyük mutlak fark (uint8). Renk değişimini de yakalar."""
    return cv2.absdiff(frame, background).max(axis=2)
