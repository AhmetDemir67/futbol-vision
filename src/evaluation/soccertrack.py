"""
SoccerTrack ground-truth anotasyonlarını okuma (değerlendirme amaçlı).

CSV formatı: 3 satırlık çok seviyeli başlık (TeamID / PlayerID / Attributes),
her kare için oyuncu ve top bounding box'ları (bb_left, bb_top, bb_width,
bb_height), tam çözünürlük piksel. Kare numaraları 1'den başlar.

Test videoları birden fazla 30 sn'lik parçanın birleşimi olduğundan, video
adındaki aralık (ör. ..._0000_0120) parçalara bölünerek ilgili CSV'ler uç uca
eklenir ve kare indeksi 0'dan başlayan video indeksine çevrilir.

Kamera: video adındaki ön ekten (F_ = yan açı, D_ = drone) anlaşılır.
Drone kareleri sabitlendiği için, `source` verilirse anotasyonlar da aynı
dönüşümle sabitlenmiş referans koordinatına taşınır.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from cameras import camera_for_video

CLIP_SEC = 30


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, header=[0, 1, 2], index_col=0)


def clip_csvs_for_video(video: Path) -> list[Path]:
    """
    'test_2min_F_20200220_1_0000_0120.mp4' -> F_..._0000_0030 ... 0090_0120 CSV'leri.
    Tek parça video adları (D_20220220_1_0030_0060.mp4) da desteklenir.
    """
    cam = camera_for_video(video)
    m = re.search(rf"({cam.file_regex})_(\d{{4}})_(\d{{4}})", Path(video).stem)
    if not m:
        raise ValueError(f"Video adından anotasyon aralığı çıkarılamadı: {video}")
    prefix, start, end = m.group(1), int(m.group(2)), int(m.group(3))
    paths = []
    for s in range(start, end, CLIP_SEC):
        # Veri setindeki dosya adlarında tarih 2020/2022 karışık (aynı maç)
        candidates = [cam.annotation_dir / f"{p}_{s:04d}_{s + CLIP_SEC:04d}.csv"
                      for p in (prefix, prefix.replace("2020", "2022"), prefix.replace("2022", "2020"))]
        path = next((c for c in candidates if c.exists()), None)
        if path is None:
            raise FileNotFoundError(f"Anotasyon bulunamadı: {candidates[0]}")
        paths.append(path)
    return paths


def _map_points(frames: np.ndarray, xs: np.ndarray, ys: np.ndarray, source) -> tuple[np.ndarray, np.ndarray]:
    """Her noktayı kendi karesinin sabitleme dönüşümüyle referans koordinatına taşır."""
    if source is None or source.transforms is None:
        return xs, ys
    T = source.transforms[np.clip(frames, 0, len(source.transforms) - 1)].astype(np.float64)  # (N,2,3)
    nx = T[:, 0, 0] * xs + T[:, 0, 1] * ys + T[:, 0, 2]
    ny = T[:, 1, 0] * xs + T[:, 1, 1] * ys + T[:, 1, 2]
    return nx, ny


def load_ball_gt(video: Path, source=None) -> pd.DataFrame:
    """
    Top ground-truth'u. Dönüş: index = video kare no (0'dan), sütunlar
    x, y (bbox merkezi), w, h — tam çözünürlük piksel.
    """
    parts = []
    offset = 0
    for path in clip_csvs_for_video(video):
        b = _read_csv(path)["BALL"]["BALL"]
        df = pd.DataFrame({
            "x": b["bb_left"] + b["bb_width"] / 2,
            "y": b["bb_top"] + b["bb_height"] / 2,
            "w": b["bb_width"],
            "h": b["bb_height"],
        })
        df.index = df.index.astype(int) - 1 + offset
        offset += len(df)
        parts.append(df)
    out = pd.concat(parts)
    out.index.name = "frame"
    out["x"], out["y"] = _map_points(out.index.to_numpy(), out.x.to_numpy(), out.y.to_numpy(), source)
    return out


def load_players_gt(video: Path, source=None) -> pd.DataFrame:
    """
    Oyuncu ground-truth'u (uzun format).
    Sütunlar: frame, team, player_id, x_foot, y_foot, left, top, w, h
    (x_foot, y_foot: bbox alt orta noktası = zemin teması).
    """
    rows = []
    offset = 0
    starts = []                      # her klip dosyasının ilk karesi (ilki hariç)
    for path in clip_csvs_for_video(video):
        df = _read_csv(path)
        teams = [t for t in df.columns.get_level_values(0).unique() if t != "BALL"]
        for team in teams:
            for pid in df[team].columns.get_level_values(0).unique():
                b = df[team][pid]
                rows.append(pd.DataFrame({
                    "frame": b.index.astype(int) - 1 + offset,
                    "team": int(team),
                    "player_id": int(pid),
                    "left": b["bb_left"].values, "top": b["bb_top"].values,
                    "w": b["bb_width"].values, "h": b["bb_height"].values,
                }))
        offset += len(df)
        starts.append(offset)
    out = pd.concat(rows, ignore_index=True).dropna()
    # Kutu merkezini referansa taşı (dönme <1° olduğundan kutu boyutu korunur)
    cx, cy = _map_points(out.frame.to_numpy(), (out.left + out.w / 2).to_numpy(),
                         (out.top + out.h / 2).to_numpy(), source)
    out["left"], out["top"] = cx - out.w / 2, cy - out.h / 2
    out["x_foot"] = out["left"] + out["w"] / 2
    out["y_foot"] = out["top"] + out["h"]
    out = _relink_clip_ids(out, starts)
    return out.sort_values(["frame", "team", "player_id"]).reset_index(drop=True)


def _relink_clip_ids(gt: pd.DataFrame, starts: list[int]) -> pd.DataFrame:
    """
    GT, 30 sn'lik klip dosyalarından birleşir ve bazı videolarda oyuncu numaraları dosyadan
    dosyaya KARIŞIR (ör. yan açı 2 dk: 750. ve 2250. karede 22 oyuncunun hepsi 50 m'ye kadar
    "sıçrıyor"). Takip ölçümünün doğru olması için her dosya sınırında yeni dosyanın
    oyuncuları, önceki karedeki en yakın oyuncunun (takım, numara) kimliğini alır
    (1/25 sn'de oyuncu ~0.3 m'den fazla yer değiştiremez). Numaralar tutarlıysa değişiklik yok.
    """
    from scipy.optimize import linear_sum_assignment

    gt = gt.copy()
    for f0 in starts:
        prev, cur = gt[gt.frame == f0 - 1], gt[gt.frame == f0]
        if not len(prev) or not len(cur):
            continue
        D = np.hypot(prev.x_foot.to_numpy()[:, None] - cur.x_foot.to_numpy()[None, :],
                     prev.y_foot.to_numpy()[:, None] - cur.y_foot.to_numpy()[None, :])
        r, c = linear_sum_assignment(D)
        old = list(zip(cur.team.to_numpy()[c], cur.player_id.to_numpy()[c]))
        new = list(zip(prev.team.to_numpy()[r], prev.player_id.to_numpy()[r]))
        mapping = {o: n for o, n in zip(old, new) if o != n}
        if not mapping:
            continue
        later = gt.frame >= f0
        keys = list(zip(gt.team[later], gt.player_id[later]))
        mapped = [mapping.get(k, k) for k in keys]
        gt.loc[later, "team"] = [m[0] for m in mapped]
        gt.loc[later, "player_id"] = [m[1] for m in mapped]
    return gt


def detection_rate(pred: dict[int, Optional[tuple[float, float]]], gt: pd.DataFrame,
                   max_dist_px: float) -> dict:
    """
    Top tespiti değerlendirmesi.
      recall    : GT'deki karelerin kaçında doğru (<= max_dist_px) tespit var
      precision : yapılan tespitlerin kaçı doğru
    """
    tp = fp = fn = 0
    errors = []
    for f, row in gt.iterrows():
        if f not in pred:
            continue
        p = pred[f]
        if p is None:
            fn += 1
            continue
        d = float(np.hypot(p[0] - row.x, p[1] - row.y))
        if d <= max_dist_px:
            tp += 1
            errors.append(d)
        else:
            fp += 1
            fn += 1
    n = tp + fn
    return {
        "frames": n,
        "recall": tp / n if n else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "mean_error_px": float(np.mean(errors)) if errors else float("nan"),
    }
