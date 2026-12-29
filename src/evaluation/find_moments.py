"""
VAR'lık an tarayıcı: veri setinin TAMAMINDA (drone, 60 x 30 sn) elle işaretli top ve
oyuncu konumlarından test edilecek anları bulur.

    python -m src.evaluation.find_moments

Gerçek konumlar burada sadece TEST ANI SEÇMEK için kullanılır (sistem kararlarını yine
kendi takibiyle verir); bulunan anlar sistemi sınamak için klip olarak kesilir.

Aranan anlar (drone, tepeden: konum ~5-15 cm; drone maç boyunca kaydığı için tek bir
homografiyle ölçülen paylar YAKLAŞIKTIR, ~1-3 m):
  GOL     : top >= 0.4 sn kale ağının içinde
  PENALTI : top >= 1 sn penaltı noktasının 1 m yakınında duruyor
  ÇİZGİ   : top bir sınır çizgisine çok yakın (|pay| <= 30 cm) — kıl payı içeride/dışarıda
  OFSAYT  : pas anında (top bir oyuncudan takım arkadaşına geçerken) pası alan oyuncu rakip
            yarıda ve savunmanın sondan ikinci oyuncusuna (ya da topa) <= 1 m yakın
Zaman: drone kare n = yan açı kare n (gerçek 25 fps); yan açı klibi = global kare // 750.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.evaluation.soccertrack import _read_csv
from src.events.goal_detector import in_goal_net
from src.preprocessing.field_detection import FieldModel

FPS = 25.0
DRONE_CLIP_FRAMES = 900         # drone dosyası 29.97 fps der: 30 "dosya saniyesi" = 900 kare
WIDE_CLIP_FRAMES = 750
BALL_R, LINE_W = 0.11, 0.12
POSSESS_M = 1.5                 # topa bu kadar yakın oyuncu topa sahip sayılır
PENALTY_SPOT_M = 11.0


def _centers(df: pd.DataFrame, team, pid) -> np.ndarray:
    b = df[team][pid]
    return np.c_[b["bb_left"] + b["bb_width"] / 2, b["bb_top"] + b["bb_height"] / 2]


def scan_clip(path: Path, model: FieldModel) -> list[dict]:
    df = _read_csv(path)
    start = int(re.search(r"_(\d{4})_\d{4}$", path.stem).group(1))
    g0 = start // 30 * DRONE_CLIP_FRAMES
    n = len(df)
    L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
    B = _centers(df, "BALL", "BALL")
    ok = np.isfinite(B).all(1)
    ball = np.full((n, 2), np.nan)
    if ok.any():
        ball[ok] = model.to_field(B[ok])
    players = []                                   # (takım, id, (n,2) saha konumu)
    for team in [t for t in df.columns.get_level_values(0).unique() if t != "BALL"]:
        for pid in df[team].columns.get_level_values(0).unique():
            P = _centers(df, team, pid)
            F = np.full((n, 2), np.nan)
            m = np.isfinite(P).all(1)
            if m.any():
                F[m] = model.to_field(P[m])
            players.append((int(team), int(pid), F))
    out = []
    t = lambda k: (g0 + k) / FPS
    rec = lambda kind, k, detail, val=np.nan: out.append(
        {"tur": kind, "sn": round(t(k), 1), "global_kare": g0 + k, "drone_klip": path.stem,
         "yan_klip": f"F_{(g0 + k) // WIDE_CLIP_FRAMES * 30:04d}", "deger": val, "ayrinti": detail})

    # GOL
    net = in_goal_net(ball[:, 0], ball[:, 1]) & ok
    k = 0
    while k < n:
        if net[k]:
            j = k
            while j < n and net[j]:
                j += 1
            if j - k >= 0.4 * FPS:
                rec("GOL", k, f"top {(j - k) / FPS:.1f} sn ağda, {'sol' if ball[k, 0] < L / 2 else 'sağ'} kale")
            k = j
        k += 1

    # PENALTI: top duruyor ve penaltı noktasında
    for gx in (PENALTY_SPOT_M, L - PENALTY_SPOT_M):
        near = ok & (np.hypot(ball[:, 0] - gx, ball[:, 1] - W / 2) <= 1.0)
        k = 0
        while k < n:
            if near[k]:
                j = k
                while j < n and near[j]:
                    j += 1
                if j - k >= FPS:
                    rec("PENALTI?", k, f"top {(j - k) / FPS:.1f} sn penaltı noktasında ({gx:.0f}, 34)")
                k = j
            k += 1

    # ÇİZGİ: kıl payı (pay = dış kenara uzaklık - yarıçap; > 0 dışarıda)
    dist = np.c_[-ball[:, 1], ball[:, 1] - W, -ball[:, 0], ball[:, 0] - L]
    names = np.array(["y0", "yW", "x0", "xL"])
    side = np.nanargmax(np.where(np.isfinite(dist), dist, -np.inf), axis=1)
    margin = dist[np.arange(n), side] - LINE_W / 2 - BALL_R
    close = ok & (np.abs(margin) <= 0.30) & ~net
    k = 0
    while k < n:
        if close[k]:
            j = k
            while j < n and close[j]:
                j += 1
            kk = k + int(np.argmin(np.abs(margin[k:j])))
            rec("ÇİZGİ", kk, f"{names[side[kk]]} çizgisi, pay {100 * margin[kk]:+.0f} cm", 100 * margin[kk])
            k = j + int(2 * FPS)                   # aynı an tekrar sayılmasın
        k += 1

    # OFSAYT: pas anları
    pos = np.stack([F for *_, F in players])                          # (P, n, 2)
    teams = np.array([tm for tm, *_ in players])
    ids = np.array([pid for _, pid, _ in players])
    d = np.linalg.norm(pos - ball[None], axis=2)                       # (P, n)
    d = np.where(np.isfinite(d), d, np.inf)
    owner = np.where(d.min(0) <= POSSESS_M, d.argmin(0), -1)
    # savunduğu kale: klipte takımın medyan x'i küçük olan sol kaleyi savunur
    mx = {tm: np.nanmedian(pos[teams == tm, :, 0]) for tm in np.unique(teams)}
    left_team = min(mx, key=mx.get)
    goal_x = {tm: (0.0 if tm == left_team else L) for tm in mx}
    last_owner, last_k = -1, -1
    for k in range(n):
        o = owner[k]
        if o < 0:
            continue
        if last_owner >= 0 and o != last_owner and teams[o] == teams[last_owner] and 3 <= k - last_k <= 3 * FPS:
            kp = last_k                                                 # pas anı: gönderen son temas
            att = teams[o]
            dfd = [tm for tm in mx if tm != att][0]
            gx = goal_x[dfd]
            depth = lambda x: np.abs(x - gx)
            dd = np.sort(depth(pos[teams == dfd, kp, 0][np.isfinite(pos[teams == dfd, kp, 0])]))
            rx = pos[o, kp, 0]
            if len(dd) >= 2 and np.isfinite(rx) and depth(rx) < L / 2:
                line = min(dd[1], depth(ball[kp, 0])) if np.isfinite(ball[kp, 0]) else dd[1]
                m_off = line - depth(rx)                                # > 0 ofsayt
                if abs(m_off) <= 1.0:
                    rec("OFSAYT", kp, f"pası alan takım {att} #{ids[o]}, çizgiye {100 * m_off:+.0f} cm "
                                      f"({'ofsayt' if m_off > 0 else 'değil'})", 100 * m_off)
        if o != last_owner or True:
            last_owner, last_k = o, k
    return out


def main() -> None:
    model = FieldModel.load(config.CALIBRATION_DIR / "homography_drone.json")
    files = sorted((config.ROOT_DIR / "archive" / "top_view" / "annotations").glob("D_*.csv"),
                   key=lambda p: int(re.search(r"_(\d{4})_\d{4}$", p.stem).group(1)))
    rows = []
    for f in files:
        rows += scan_clip(f, model)
    df = pd.DataFrame(rows)
    out = config.OUTPUT_DIR / "var"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "var_anlari.csv", index=False)
    print(f"{len(files)} drone klibi tarandı ({len(files) * DRONE_CLIP_FRAMES / FPS / 60:.0f} dk)")
    for kind, g in df.groupby("tur"):
        print(f"\n== {kind}: {len(g)}")
        show = g.reindex(g.deger.abs().sort_values().index) if kind in ("ÇİZGİ", "OFSAYT") else g
        print(show.head(12)[["sn", "drone_klip", "yan_klip", "ayrinti"]].to_string(index=False))
    print("\nKaydedildi:", out / "var_anlari.csv")


if __name__ == "__main__":
    main()
