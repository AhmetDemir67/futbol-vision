"""
Koşu mesafesi / hız hesabı (Adım 9).

    python -m src.analytics.distance_speed                  # yan açı
    python -m src.analytics.distance_speed --camera drone

Yöntem:
  1. Her oyuncu izinin saha koordinatı (metre, homografi ile) alınır.
  2. YUMUŞATMA (Savitzky-Golay süzgeci, ~1 sn pencere): ham konum her karede
     birkaç on santimetre - birkaç metre titrer (tespit kutusu oynar; yan açıda
     uzak kenarda 1 piksel ~ 1 m). Titreme, adım adım toplanınca "koşu" gibi
     birikir: 25 fps'de her karede 20 cm'lik rastgele sıçrama, hiç kıpırdamayan
     oyuncuya dakikada 300 m yazdırır. Savitzky-Golay, pencere içindeki noktalara
     2. derece polinom uydurur: gürültüyü bastırırken gerçek hızlanma ve dönüşleri
     (hareketli ortalamadan daha iyi) korur.
  3. Adım uzunluğu = ardışık yumuşatılmış konumlar arası öklid mesafe;
     hız = adım x fps. Fiziksel sınırın (MAX_PLAYER_SPEED_KMH) üstündeki adımlar
     gürültüdür, sınıra kırpılır.
  4. Oyuncu başına: toplam mesafe, dakika başı mesafe (izler kopabildiği için
     karşılaştırmada bu kullanılır), ortalama / en yüksek hız, sprint sayısı.

Doğrulama: SoccerTrack'teki elle işaretlenmiş oyuncu konumlarından aynı yöntemle
"gerçek" mesafe/hız hesaplanır; takip izleri GT oyuncularıyla kare kare
eşleştirilip aynı karelerdeki hız ve mesafe karşılaştırılır.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

import config
from src.detection.player_detector import TEAM_OTHER, detect_video_players
from src.evaluation.eval_players import gt_anchors, match
from src.preprocessing.video_source import VideoSource
from src.tracking.player_tracker import track_players


GT_SMOOTH_SEC = 0.5


def kinematics(tracks: pd.DataFrame, fps: float, smooth_sec: float = config.SPEED_SMOOTH_SEC,
               id_col: str = "player_id") -> pd.DataFrame:
    """
    Kare başına yumuşatılmış konum (sx, sy), adım (step_m) ve hız (speed_kmh).
    tracks: frame, <id_col>, field_x, field_y. İz içindeki kare boşlukları (kopma)
    ayrı parça sayılır; parçalar arası mesafe eklenmez.
    """
    vmax = config.MAX_PLAYER_SPEED_KMH / 3.6 / fps          # kare başına en fazla metre
    win = int(round(smooth_sec * fps)) | 1
    out = []
    for pid, g in tracks.sort_values("frame").groupby(id_col):
        f = g.frame.to_numpy()
        seg = np.concatenate([[0], np.cumsum(np.diff(f) != 1)])
        for s in np.unique(seg):
            m = seg == s
            x, y = g.field_x.to_numpy()[m], g.field_y.to_numpy()[m]
            if win > 3 and len(x) > win:
                x, y = savgol_filter(x, win, 2), savgol_filter(y, win, 2)
            step = np.concatenate([[0.0], np.minimum(np.hypot(np.diff(x), np.diff(y)), vmax)])
            out.append(pd.DataFrame({"frame": f[m], id_col: pid, "sx": x, "sy": y, "step_m": step,
                                     "speed_kmh": step * fps * 3.6}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def player_stats(kin: pd.DataFrame, tracks: pd.DataFrame, fps: float, id_col: str = "player_id",
                 min_sec: float = config.STATS_MIN_TRACK_SEC) -> pd.DataFrame:
    """Oyuncu başına özet tablo. min_sec'ten kısa izler (gürültü / parça) atılır."""
    info = tracks.groupby(id_col).agg(team=("team", lambda s: s.mode().iat[0]),
                                      **({"is_keeper": ("is_keeper", "max")} if "is_keeper" in tracks else {}))
    rows = []
    for pid, g in kin.groupby(id_col):
        sec = len(g) / fps
        if sec < min_sec:
            continue
        # En yüksek hız: 1 sn'lik kayan ortalamanın en büyüğü (tek karelik sıçramalar değil)
        v1 = g.speed_kmh.rolling(max(1, int(fps)), min_periods=1).mean()
        sprint = (v1 >= config.SPRINT_KMH).astype(int)
        starts = int(((sprint.diff() == 1) | ((sprint.index == g.index[0]) & (sprint == 1))).sum())
        dist = float(g.step_m.sum())
        rows.append({id_col: pid, "takim": int(info.at[pid, "team"]),
                     "kaleci": bool(info.at[pid, "is_keeper"]) if "is_keeper" in info else False,
                     "sure_sn": round(sec, 1), "mesafe_m": round(dist, 1),
                     "m_dk": round(dist / sec * 60, 1),
                     "ort_hiz_kmh": round(dist / sec * 3.6, 2), "max_hiz_kmh": round(float(v1.max()), 1),
                     "sprint": starts, "sprint_m": round(float(g.step_m[sprint == 1].sum()), 1)})
    cols = [id_col, "takim", "kaleci", "sure_sn", "mesafe_m", "m_dk", "ort_hiz_kmh", "max_hiz_kmh", "sprint", "sprint_m"]
    if not rows:                      # çok kısa klip: min_sec'i geçen iz yok -> boş tablo (çökme yerine)
        return pd.DataFrame(columns=cols).astype({id_col: int, "takim": int, "kaleci": bool, "sure_sn": float,
                                                  "mesafe_m": float, "m_dk": float, "ort_hiz_kmh": float,
                                                  "max_hiz_kmh": float, "sprint": int, "sprint_m": float})
    return pd.DataFrame(rows, columns=cols).sort_values(["takim", "mesafe_m"], ascending=[True, False]).reset_index(drop=True)


def gt_tracks(source: VideoSource) -> pd.DataFrame:
    """GT oyuncuları, takip çıktısıyla aynı biçimde (gid = takım_numara)."""
    gt = gt_anchors(source)
    F = source.field_model().to_field(gt[["ax", "ay"]].to_numpy())
    gt["field_x"], gt["field_y"] = F[:, 0], F[:, 1]
    gt["gid"] = gt.team.astype(str) + "_" + gt.player_id.astype(str)
    return gt


def compare_with_gt(tracks: pd.DataFrame, gt: pd.DataFrame, fps: float, smooth_sec: float,
                    gt_smooth_sec: float = GT_SMOOTH_SEC) -> dict:
    """
    Aynı karelerde takip hızı ile GT hızı; GT oyuncusu başına, eşleştiği karelerdeki
    takip mesafesi ile GT mesafesi. GT'nin yumuşatması SABİT tutulur (elle çizilen
    kutular da biraz titrer); yalnızca takibin penceresi değiştirilir — ikisini aynı
    pencereyle yumuşatmak, büyük pencerede ikisini de düzleştirip hatayı olduğundan
    küçük gösterirdi.
    """
    kin_t = kinematics(tracks, fps, smooth_sec)[["frame", "player_id", "speed_kmh", "step_m"]]
    kin_g = kinematics(gt, fps, gt_smooth_sec, id_col="gid")[["frame", "gid", "speed_kmh", "step_m"]]
    m = match(tracks, gt)
    pairs = pd.DataFrame({"frame": tracks.loc[m["det"], "frame"].to_numpy(),
                          "player_id": tracks.loc[m["det"], "player_id"].to_numpy(),
                          "gid": gt.loc[m["gt"], "gid"].to_numpy()})
    pairs = pairs.merge(kin_t.rename(columns={"speed_kmh": "vt", "step_m": "st"}), on=["frame", "player_id"]) \
                 .merge(kin_g.rename(columns={"speed_kmh": "vg", "step_m": "sg"}), on=["frame", "gid"])
    vt, vg = pairs.vt.to_numpy(), pairs.vg.to_numpy()
    per = pairs.groupby("gid")[["st", "sg"]].sum()
    per = per[per.sg > 20]                                     # en az 20 m koşu izlenmiş oyuncular
    rel = (per.st - per.sg) / per.sg
    return {
        "eşleşen kare": len(pairs),
        "hız MAE (km/s)": float(np.mean(np.abs(vt - vg))),
        "hız medyan hata (km/s)": float(np.median(np.abs(vt - vg))),
        "mesafe göreli hata (medyan)": float(np.median(rel)),
        "mesafe mutlak göreli hata (medyan)": float(np.median(np.abs(rel))),
        "takip toplam / GT toplam": float(per.st.sum() / per.sg.sum()),
    }


def show(*paths) -> None:
    """Sonuç dosyalarını işletim sisteminin varsayılan programıyla aç (resim görüntüleyici, Excel)."""
    for p in paths:
        try:
            if sys.platform == "win32":
                os.startfile(str(p))
            else:
                import subprocess
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(p)])
        except OSError as e:
            print("Açılamadı:", p, e)


def save_stats_figure(stats: pd.DataFrame, path, title: str = "") -> None:
    """İz başına dakikada mesafe ve en yüksek hız (takım renginde çubuklar)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = stats[stats.takim != TEAM_OTHER].sort_values(["takim", "m_dk"], ascending=[True, False])
    colors = s.takim.map({0: "#d9534f", 1: "#337ab7"}).fillna("#999999")
    labels = [f"#{int(p)}" for p in s.player_id]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(max(8, 0.35 * len(s)), 6.5), sharex=True)
    a1.bar(labels, s.m_dk, color=colors)
    a1.set_ylabel("dakikada mesafe (m)")
    a1.set_title(title or "Oyuncu istatistikleri (iz başına; kırmızı = takım 0, mavi = takım 1)")
    a2.bar(labels, s.max_hiz_kmh, color=colors)
    a2.axhline(config.SPRINT_KMH, color="k", ls="--", lw=1)
    a2.text(0, config.SPRINT_KMH + 0.5, "sprint eşiği", fontsize=8)
    a2.set_ylabel("en yüksek hız (km/s)")
    a2.tick_params(axis="x", rotation=90, labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def compute(source: VideoSource) -> tuple[pd.DataFrame, pd.DataFrame]:
    tracks = track_players(detect_video_players(source), source.field_model(), source.fps, source.camera)
    kin = kinematics(tracks, source.fps, source.camera.get("SPEED_SMOOTH_SEC"))
    return tracks, player_stats(kin, tracks, source.fps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", choices=list(config.TEST_VIDEOS), default="wide")
    ap.add_argument("--video", default=None)
    ap.add_argument("--no-window", action="store_true", help="sonuçları otomatik açma")
    args = ap.parse_args()
    source = VideoSource(args.video or config.TEST_VIDEOS[args.camera])
    fps = source.fps
    tracks, stats = compute(source)

    out = config.OUTPUT_DIR / "stats"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"oyuncu_istatistik_{source.video.stem}.csv"
    stats.to_csv(path, index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 60):
        print(stats.head(30).to_string(index=False))
    field = stats[stats.takim != TEAM_OTHER]
    print("\nTakım özeti (izlenen süreye oranla, m/dk):")
    print(field.groupby("takim").apply(lambda d: round(d.mesafe_m.sum() / d.sure_sn.sum() * 60, 1)).to_string())
    fig_path = out / f"oyuncu_istatistik_{source.video.stem}.png"
    save_stats_figure(stats, fig_path)
    print("Kaydedildi:", path, "ve", fig_path.name)
    if not args.no_window:
        show(fig_path)

    gt = gt_tracks(source)
    print("\nGT ile karşılaştırma (yumuşatma penceresinin etkisi):")
    for w in (0.0, 0.5, 1.0, 2.0, 4.0):
        r = compare_with_gt(tracks, gt, fps, w)
        print(f"  pencere {w:.1f} sn: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                                  for k, v in r.items()))


if __name__ == "__main__":
    main()
