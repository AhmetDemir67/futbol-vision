"""
Isı haritası üretimi (Adım 9).

    python -m src.analytics.heatmap                  # yan açı
    python -m src.analytics.heatmap --camera drone

Yöntem:
  1. Oyuncunun (veya takımın) her karedeki saha konumu (metre) 1 m x 1 m'lik
     ızgarada sayılır: 2B histogram = "hangi karede ne kadar kaldı".
  2. Gauss bulanıklaştırma (sigma = HEATMAP_SIGMA m): konum ölçümü birkaç metre
     titreyebilir ve seyrek histogram noktalı görünür; bulanıklaştırma sürekli bir
     yoğunluk yüzeyi verir (çekirdek yoğunluk kestirimi / KDE ile aynı fikir).
  3. Toplamı 1 olacak şekilde normalize edilir (izlenme süreleri farklı oyuncular
     karşılaştırılabilsin) ve kuşbakışı saha şablonunun üstüne yarı saydam çizilir.

Doğrulama: aynı karelerdeki GT oyuncu konumlarından aynı harita çıkarılır;
benzerlik = histogram kesişimi  sum(min(A, B))  (1 = aynı dağılım, 0 = hiç örtüşmüyor).
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

import config
from src.analytics.distance_speed import compute, gt_tracks, show
from src.detection.player_detector import TEAM_OTHER
from src.preprocessing.field_detection import pitch_polylines
from src.preprocessing.video_source import VideoSource

BIN_M = 1.0
TEAM_CMAPS = {0: "Reds", 1: "Blues"}


def occupancy(fx: np.ndarray, fy: np.ndarray, sigma_m: float = config.HEATMAP_SIGMA) -> np.ndarray:
    """(W/BIN, L/BIN) yoğunluk ızgarası, toplamı 1. Saha dışındaki noktalar sınıra kırpılır."""
    L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
    ok = np.isfinite(fx) & np.isfinite(fy)
    x = np.clip(fx[ok], 0, L - 1e-6)
    y = np.clip(fy[ok], 0, W - 1e-6)
    H, _, _ = np.histogram2d(y, x, bins=[int(W / BIN_M), int(L / BIN_M)], range=[[0, W], [0, L]])
    H = gaussian_filter(H, sigma_m / BIN_M)
    return H / H.sum() if H.sum() else H


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Histogram kesişimi: iki dağılımın ortak kütlesi (0-1)."""
    return float(np.minimum(a, b).sum())


def draw_pitch(ax) -> None:
    ax.set_facecolor("#2e6b34")
    for pl in pitch_polylines():
        ax.plot(pl[:, 0], pl[:, 1], color="white", lw=1)
    ax.set_xlim(-2, config.FIELD_LENGTH_M + 2)
    ax.set_ylim(config.FIELD_WIDTH_M + 2, -2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def draw_heatmap(ax, H: np.ndarray, cmap: str, title: str) -> None:
    draw_pitch(ax)
    Hm = np.ma.masked_less(H, H.max() * 0.05)            # çok soğuk bölgeler şeffaf: çim görünsün
    ax.imshow(Hm, extent=[0, config.FIELD_LENGTH_M, config.FIELD_WIDTH_M, 0], cmap=cmap, alpha=0.75,
              interpolation="bilinear")
    ax.set_title(title, fontsize=9)


def team_maps(tracks: pd.DataFrame, team_col: str = "team") -> dict[int, np.ndarray]:
    return {int(t): occupancy(g.field_x.to_numpy(), g.field_y.to_numpy())
            for t, g in tracks.groupby(team_col) if t != TEAM_OTHER}


def save_team_figure(maps: dict[int, np.ndarray], path, subtitle: str = "") -> None:
    fig, axes = plt.subplots(1, len(maps), figsize=(6 * len(maps), 4.2))
    for ax, (t, H) in zip(np.atleast_1d(axes), sorted(maps.items())):
        draw_heatmap(ax, H, TEAM_CMAPS.get(t, "Greens"), f"Takım {t} {subtitle}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_player_figure(tracks: pd.DataFrame, stats: pd.DataFrame, path, per_team: int = 6) -> None:
    """Her takımdan en uzun izlenen oyuncuların ısı haritaları."""
    rows = [stats[stats.takim == t].nlargest(per_team, "sure_sn") for t in (0, 1)]
    n = max(len(r) for r in rows)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 5.0), squeeze=False)
    for r_i, sel in enumerate(rows):
        for c_i in range(n):
            ax = axes[r_i, c_i]
            if c_i >= len(sel):
                ax.axis("off")
                continue
            p = sel.iloc[c_i]
            g = tracks[tracks.player_id == p.player_id]
            H = occupancy(g.field_x.to_numpy(), g.field_y.to_numpy())
            draw_heatmap(ax, H, TEAM_CMAPS[r_i], f"#{int(p.player_id)}  {p.mesafe_m:.0f} m, {p.sure_sn:.0f} sn")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", choices=list(config.TEST_VIDEOS), default="wide")
    ap.add_argument("--video", default=None)
    ap.add_argument("--no-window", action="store_true", help="resimleri otomatik açma")
    args = ap.parse_args()
    source = VideoSource(args.video or config.TEST_VIDEOS[args.camera])
    tracks, stats = compute(source)
    out = config.OUTPUT_DIR / "stats"
    out.mkdir(parents=True, exist_ok=True)
    stem = source.video.stem

    ours = team_maps(tracks)
    gt = gt_tracks(source)
    ref = team_maps(gt)
    # Takım numaraları keyfi (K-means kümesi): GT'ye en iyi uyan eşlemeyle numaralandır,
    # böylece "sistem" ve "gerçek" resimlerinde aynı takım aynı yerde / renkte olur
    direct = similarity(ours[0], ref[0]) + similarity(ours[1], ref[1])
    swap = similarity(ours[0], ref[1]) + similarity(ours[1], ref[0])
    if swap > direct:
        ours = {1 - k: v for k, v in ours.items()}
        tracks = tracks.assign(team=tracks.team.map(lambda t: 1 - t if t in (0, 1) else t))
        stats = stats.assign(takim=stats.takim.map(lambda t: 1 - t if t in (0, 1) else t))
    save_team_figure(ours, out / f"isi_haritasi_takim_{stem}.png", "(sistem)")
    save_team_figure(ref, out / f"isi_haritasi_takim_{stem}_GT.png", "(gerçek)")
    save_player_figure(tracks, stats, out / f"isi_haritasi_oyuncu_{stem}.png")
    for t in (0, 1):
        print(f"Takım {t}: sistem ~ gerçek benzerlik {similarity(ours[t], ref[t]):.3f}")
    print(f"Karşılaştırma için: iki GT takımı birbirine {similarity(ref[0], ref[1]):.3f} benziyor")
    print("Kaydedildi:", out)
    if not args.no_window:
        show(out / f"isi_haritasi_takim_{stem}.png", out / f"isi_haritasi_takim_{stem}_GT.png",
             out / f"isi_haritasi_oyuncu_{stem}.png")


if __name__ == "__main__":
    main()
