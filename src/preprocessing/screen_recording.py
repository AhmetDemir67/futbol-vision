"""
Ekran kaydı (OBS vb.) temizliği: tekrarlanan kareleri at, kaynak kare hızıyla sessiz mp4 yaz, istenirse kırp.

Site videosu tarayıcıda 25 fps oynarken OBS 60 fps kaydeder: her kaynak karesi 2-3 kez yazılır. Ardışık karelerin en büyük
piksel farkı iki tepelidir (tekrar <= ~10, yeni kare > 100; 480x270 gri) -> eşik 30. Kaynak hızı = yeni kare sayısı /
süre, en yakın 25 / 30'a yuvarlanır. Sitenin "pozisyon kes" kliplerinde görüntü 1808x1017'lik bir alanda, altında
site bandı / reklam ve yanlarda siyah boşluk var -> --kirp x0,y0,x1,y1 (ya da --otokirp: siyah sütunlar ve sabit
alt bant otomatik bulunur).

    python -m src.preprocessing.screen_recording girdi.mp4 cikti.mp4 [--otokirp]
"""
from __future__ import annotations

import argparse
import subprocess

import cv2
import numpy as np


def auto_crop(path: str) -> tuple[int, int, int, int]:
    """Siyah kenar sütunları / satırları ve kareler arasında hiç değişmeyen alt bandı dışarıda bırakan kutu."""
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    acc = []
    for i in np.linspace(0, max(0, n - 10), 15).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, im = cap.read()
        if ok:
            acc.append(im.astype(np.int16))
    A = np.stack(acc)
    m, s = A.mean(0).mean(2), A.std(0).mean(2)
    h, w = m.shape
    cols = np.where(m.mean(0) >= 12)[0]
    x0, x1 = int(cols.min()), int(cols.max()) + 1
    live = (m.mean(1) >= 12) & (s[:, x0:x1].mean(1) >= 2.0)          # karanlık değil ve kareler arasında değişen
    # en uzun kesintisiz canlı satır dizisi (alttaki hareketli reklam bandı ayrı bir dizi olarak kalır)
    best, start = (0, 0), None
    for y, v in enumerate(list(live) + [False]):
        if v and start is None:
            start = y
        elif not v and start is not None:
            if y - start > best[1] - best[0]:
                best = (start, y)
            start = None
    y0, y1 = best
    return x0, y0, x1, y1


def clean(src: str, dst: str, crop: tuple[int, int, int, int] | None = None, thresh: int = 30) -> dict:
    import imageio_ffmpeg

    cap = cv2.VideoCapture(src)
    rec_fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    keep, last = [], None
    while True:
        ok, im = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(im, (480, 270)), cv2.COLOR_BGR2GRAY).astype(np.int16)
        if last is None or np.abs(g - last).max() > thresh:
            keep.append(im if crop is None else im[crop[1]:crop[3], crop[0]:crop[2]])
            last = g
    dur = n / rec_fps
    raw = len(keep) / dur
    fps = min((25, 30, 50, 60), key=lambda f: abs(f - raw))
    h, w = keep[0].shape[:2]
    w2, h2 = w - w % 2, h - h % 2                                      # libx264 çift boyut ister
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w2}x{h2}", "-r", str(fps), "-i", "-",
                           "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", dst],
                          stdin=subprocess.PIPE)
    for im in keep:
        ff.stdin.write(np.ascontiguousarray(im[:h2, :w2]).tobytes())
    ff.stdin.close()
    ff.wait()
    return {"kayit_fps": rec_fps, "kare": n, "yeni_kare": len(keep), "olculen_fps": round(raw, 2), "fps": fps,
            "boyut": f"{w2}x{h2}", "sure_sn": round(dur, 2), "kirp": crop}


def main() -> None:
    ap = argparse.ArgumentParser(description="Ekran kaydını temizle")
    ap.add_argument("girdi")
    ap.add_argument("cikti")
    ap.add_argument("--otokirp", action="store_true")
    ap.add_argument("--kirp", default=None, help="x0,y0,x1,y1")
    a = ap.parse_args()
    crop = auto_crop(a.girdi) if a.otokirp else (tuple(map(int, a.kirp.split(","))) if a.kirp else None)
    print(clean(a.girdi, a.cikti, crop))


if __name__ == "__main__":
    main()
