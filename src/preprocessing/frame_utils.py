"""
Video okuma, kare çıkarma, normalizasyon ve kayıt yardımcıları (Adım 2).

Tüm modüller videoya bu dosya üzerinden erişir; böylece ölçekleme ve kare
atlama gibi ayarlar tek bir yerde uygulanır.

Komut satırından ffmpeg işlemleri:
    python -m src.preprocessing.frame_utils trim  girdi.mp4 -o cikti.mp4 --start 0 --duration 90
    python -m src.preprocessing.frame_utils concat a.mp4 b.mp4 c.mp4 -o cikti.mp4
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

PathLike = Union[str, Path]


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration_sec(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0


# ---------------------------------------------------------------------------
# Okuma
# ---------------------------------------------------------------------------
def open_video(path: PathLike) -> cv2.VideoCapture:
    """Videoyu açar; açılamazsa anlaşılır bir hata fırlatır."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Video bulunamadı: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Video açılamadı: {path}")
    return cap


def get_video_info(path: PathLike) -> VideoInfo:
    cap = open_video(path)
    try:
        return VideoInfo(
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


def iter_frames(
    path: PathLike,
    step: int = 1,
    scale: float = 1.0,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    seek: bool = True,
) -> Iterator[Tuple[int, np.ndarray]]:
    """
    Videonun karelerini (kare_no, BGR kare) olarak sırayla üretir.

    step        : her `step` karede bir kare döndürülür (atlanan kareler decode
                  edilmez, sadece grab edilir -> hızlı)
    scale       : kareler bu oranda yeniden boyutlandırılır
    start_frame : başlangıç karesi (dahil)
    end_frame   : bitiş karesi (hariç); None ise video sonuna kadar
    seek        : True: başlangıca doğrudan atla (hızlı); False: baştan sırayla oku (değişken kare
                  hızlı videolarda bile kesin; paralel işlemede atlama güvenilmezse kullanılır)
    """
    if step < 1:
        raise ValueError("step >= 1 olmalı")
    cap = open_video(path)
    try:
        if start_frame > 0 and seek:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        elif start_frame > 0:
            for _ in range(start_frame):
                if not cap.grab():
                    return
        idx = start_frame
        while end_frame is None or idx < end_frame:
            if (idx - start_frame) % step == 0:
                ok, frame = cap.read()
                if not ok:
                    break
                yield idx, resize_frame(frame, scale)
            elif not cap.grab():
                break
            idx += 1
    finally:
        cap.release()


def read_frame_at(path: PathLike, frame_idx: int, scale: float = 1.0) -> np.ndarray:
    """Tek bir kareyi okur (debug ve kalibrasyon için)."""
    cap = open_video(path)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            raise IndexError(f"Kare okunamadı: {frame_idx}")
        return resize_frame(frame, scale)
    finally:
        cap.release()


def extract_frames(
    path: PathLike, out_dir: PathLike, every_n: int = 25, scale: float = 1.0, ext: str = "jpg"
) -> list[Path]:
    """Her `every_n` karede bir kareyi diske kaydeder, kaydedilen yolları döndürür."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for idx, frame in iter_frames(path, step=every_n, scale=scale):
        p = out_dir / f"frame_{idx:06d}.{ext}"
        save_frame(frame, p)
        saved.append(p)
    return saved


# ---------------------------------------------------------------------------
# Ön işleme
# ---------------------------------------------------------------------------
def resize_frame(frame: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return frame
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=interp)


def normalize_frame(frame: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """
    Aydınlatma normalizasyonu: LAB uzayında sadece L (parlaklık) kanalına
    CLAHE uygulanır, renk bilgisi (a, b) korunur. Gölge/bulut kaynaklı
    parlaklık farklarını azaltarak renk eşiklemesini kararlı hale getirir.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------------------
# Kayıt
# ---------------------------------------------------------------------------
def save_frame(frame: np.ndarray, path: PathLike) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # cv2.imwrite Windows'ta ASCII olmayan yollarda başarısız olabilir -> imencode
    ok, buf = cv2.imencode(path.suffix, frame)
    if not ok:
        raise IOError(f"Kare kodlanamadı: {path}")
    buf.tofile(str(path))
    return path


class VideoWriter:
    """
    İlk kare geldiğinde boyutu otomatik belirleyen, context manager destekli
    video yazıcı.

        with VideoWriter("out.mp4", fps=25) as w:
            for _, f in iter_frames(...):
                w.write(f)
    """

    def __init__(self, path: PathLike, fps: float, fourcc: str = "mp4v"):
        self.path = Path(path)
        self.fps = fps
        self.fourcc = cv2.VideoWriter_fourcc(*fourcc)
        self._writer: Optional[cv2.VideoWriter] = None
        self.frames_written = 0

    def write(self, frame: np.ndarray) -> None:
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            h, w = frame.shape[:2]
            self._writer = cv2.VideoWriter(str(self.path), self.fourcc, self.fps, (w, h))
            if not self._writer.isOpened():
                raise IOError(f"Video yazıcı açılamadı: {self.path}")
        self._writer.write(frame)
        self.frames_written += 1

    def release(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


# ---------------------------------------------------------------------------
# ffmpeg ile kesme / birleştirme (yeniden kodlama yok -> kayıpsız ve hızlı)
# ---------------------------------------------------------------------------
def _ffmpeg_exe() -> str:
    import imageio_ffmpeg  # sistemde ffmpeg olmasa da çalışsın diye paket binary'si
    return imageio_ffmpeg.get_ffmpeg_exe()


def _run_ffmpeg(args: Sequence[str]) -> None:
    cmd = [_ffmpeg_exe(), "-v", "error", "-y", *args]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg hatası:\n{result.stderr}")


def trim_video(src: PathLike, dst: PathLike, start_sec: float, duration_sec: float) -> Path:
    """Videodan [start, start+duration] aralığını keser (stream copy)."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(["-ss", str(start_sec), "-i", str(src), "-t", str(duration_sec), "-c", "copy", str(dst)])
    return dst


def concat_videos(srcs: Sequence[PathLike], dst: PathLike) -> Path:
    """Aynı codec/çözünürlükteki videoları uç uca ekler (stream copy)."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        for s in srcs:
            f.write(f"file '{Path(s).resolve().as_posix()}'\n")
        list_path = f.name
    try:
        _run_ffmpeg(["-f", "concat", "-safe", "0", "-i", list_path, "-c", "copy", str(dst)])
    finally:
        Path(list_path).unlink(missing_ok=True)
    return dst


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Video kesme/birleştirme yardımcıları")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_trim = sub.add_parser("trim", help="Videodan bir aralık kes")
    p_trim.add_argument("src")
    p_trim.add_argument("-o", "--output", required=True)
    p_trim.add_argument("--start", type=float, default=0.0)
    p_trim.add_argument("--duration", type=float, required=True)

    p_cat = sub.add_parser("concat", help="Videoları uç uca birleştir")
    p_cat.add_argument("srcs", nargs="+")
    p_cat.add_argument("-o", "--output", required=True)

    p_info = sub.add_parser("info", help="Video bilgisi")
    p_info.add_argument("src")

    args = parser.parse_args()
    if args.cmd == "trim":
        print(trim_video(args.src, args.output, args.start, args.duration))
    elif args.cmd == "concat":
        print(concat_videos(args.srcs, args.output))
    else:
        print(get_video_info(args.src))


if __name__ == "__main__":
    _cli()
