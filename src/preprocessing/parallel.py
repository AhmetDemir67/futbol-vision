"""
Kare işleme döngülerini işlemci çekirdeklerine paylaştırma (oyuncu ve top adayı tespiti).

Oyuncu ve top dedektörü her kareyi BAĞIMSIZ işler (kareden kareye taşınan durum yok; arka plan
videonun tamamından önceden hesaplanır). Bu yüzden video ardışık parçalara bölünür, her parça ayrı
bir süreçte işlenir, sonuçlar sırayla birleştirilir: sonuç tek süreçteki ile birebir aynıdır.

Güvenlik önlemleri:
  - Parçanın başına "atlama" (CAP_PROP_POS_FRAMES) bazı videolarda (değişken kare hızı) birkaç kare
    şaşabilir. İlk iki parça sınırında atlayarak ve baştan sırayla okuyarak alınan kareler
    karşılaştırılır; aynı değilse işçiler parçalarının başına sırayla okuyarak gelir (biraz yavaş, kesin).
  - Sabitleme, saha modeli ve arka plan işçilerden ÖNCE ana süreçte hesaplanıp önbelleğe yazılır
    (her işçi yeniden hesaplamasın).
  - Ana süreçte değiştirilmiş config değerleri işçilere aktarılır (ölçüm / ayar betikleri).
  - Zaten bir işçi süreçte çalışılıyorsa (ölçüm betiklerinin kendi havuzu) iç içe havuz açılmaz.

İşçi sayısı: config.N_WORKERS (varsayılan 6), FUTBOLAI_IS ortam değişkeni ya da main.py / demo.py --is.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import config

MIN_CHUNK_FRAMES = 150        # bundan kısa parçalar için süreç açmaya değmez


def default_jobs() -> int:
    if mp.parent_process() is not None:        # bir işçi süreçteyiz: iç içe havuz yok
        return 1
    env = os.environ.get("FUTBOLAI_IS")
    n = int(env) if env else int(getattr(config, "N_WORKERS", 1))
    return max(1, min(n, os.cpu_count() or 1))


def chunks(n_frames: int, jobs: int) -> list[tuple[int, int]]:
    k = max(1, min(jobs, n_frames // MIN_CHUNK_FRAMES))
    b = np.linspace(0, n_frames, k + 1).astype(int)
    return [(int(b[i]), int(b[i + 1])) for i in range(k)]


def seek_is_exact(video, frames: list[int]) -> bool:
    """Atlayarak okunan kareler baştan sırayla okunanlarla aynı mı (verilen kare numaralarında)."""
    from src.preprocessing.frame_utils import iter_frames

    for f in frames:
        a = next(iter_frames(video, start_frame=f, end_frame=f + 1), (None, None))[1]
        b = next(iter_frames(video, start_frame=f, end_frame=f + 1, seek=False), (None, None))[1]
        if a is None or b is None or a.shape != b.shape or not np.array_equal(a, b):
            return False
    return True


def _config_snapshot() -> dict:
    out = {}
    for k, v in vars(config).items():
        if k.isupper():
            try:
                pickle.dumps(v)
            except Exception:
                continue
            out[k] = v
    return out


def _init_worker(cfg: dict) -> None:
    for k, v in cfg.items():
        setattr(config, k, v)
    # Her işçi tek çekirdek: OpenCV kendi içinde de bütün çekirdekleri açıyordu; 6 işçi x tüm çekirdekler
    # işlemciyi %100'e kilitliyordu (halı saha çalıştırmasında görüldü). Paralellik süreç düzeyinde zaten var.
    import cv2
    cv2.setNumThreads(1)


def _range_fn(kind: str):
    if kind == "players":
        from src.detection.player_detector import detect_range
    elif kind == "ball":
        from src.detection.ball_detector import detect_range
    else:
        raise ValueError(kind)
    return detect_range


def _work(kind: str, video, camera, start: int, end: int, seek: bool) -> list:
    from src.preprocessing.video_source import VideoSource

    return _range_fn(kind)(VideoSource(video, camera), start, end, seek=seek, progress=False)


def map_frames(kind: str, source, jobs: int | None = None, progress: bool = True, label: str = "") -> list:
    """
    kind ("players" / "ball") dedektörünü videonun bütün karelerinde çalıştırır; satırları kare sırasıyla döndürür.
    """
    n = source.info.frame_count
    if kind == "players" and source.camera.get("PLAYER_BG_METHOD") == "mog2":
        jobs = 1                    # MOG2 kareden kareye öğrenir: parçalara bölünemez
    parts = chunks(n, jobs or default_jobs())
    if len(parts) == 1:
        return _range_fn(kind)(source, 0, n, seek=True, progress=progress)

    source.field_model()            # işçilerden önce: kalibrasyon ve arka plan önbellekte olsun
    source.background()
    if source.camera.get("BALL_NOISE_K") or source.camera.get("PLAYER_NOISE_K"):
        source.background_noise()
    seek = seek_is_exact(source.video, [a for a, _ in parts[1:3]])
    if progress:
        print(f"  {label}: {len(parts)} parça, {len(parts)} işlemci çekirdeğinde"
              + ("" if seek else " (atlama güvenilmez: parçalar baştan okunuyor)"), flush=True)
    out: list = [None] * len(parts)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(len(parts), mp_context=ctx, initializer=_init_worker,
                             initargs=(_config_snapshot(),)) as ex:
        futs = {ex.submit(_work, kind, source.video, source.camera, a, b, seek): i for i, (a, b) in enumerate(parts)}
        for done, f in enumerate(as_completed(futs), 1):
            out[futs[f]] = f.result()
            if progress:
                print(f"  {label}: parça {done}/{len(parts)} bitti", flush=True)
    return [row for part in out for row in part]
