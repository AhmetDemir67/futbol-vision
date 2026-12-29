"""
Canlı ofsayt çizgisi (demo menüsü: "Ofsayt cizgisi (canli)").

VAR modülündeki ofsayt kuralının her kare için hesaplanan hâli (src/extensions/var.py
offside_check'in canlı karşılığı). Her kare için:

  1. Hücum eden takım = TOPA SAHİP takım: topa POSS_DIST_M'den yakın oyuncusu en az
     POSS_MIN_FRAMES ardışık karede olan takım; rakip topu alana kadar sahiplik sürer.
     (İlk sürüm "topun bulunduğu yarı"ydı: top orta saha çevresindeyken yanlış takımı
     hücumda sayıp savunan takımın oyuncularını "10 m ofsayt" gösterdi.) Sahiplik henüz
     bilinmiyorsa yarı kuralı (histerezisle: top karşı yarıya HYST_M girince değişir).
  2. Ofsayt çizgisi: savunan takımın kendi kale çizgisine göre sondan İKİNCİ oyuncusu
     (kaleci dahil); top ondan da ilerideyse topun hizası. Çizgi orta sahanın gerisine
     geçemez (kendi yarı sahasındaki oyuncu ofsayt olamaz).
  3. Çizgi zamanda kayan ortancayla yumuşatılır (tek karelik konum titremesi çizgiyi zıplatmasın).
  4. Hücum eden takımdan rakip yarı sahadaki oyuncular: pay = çizgiden ne kadar ileride (m).
       pay >  sigma           -> "ofsayt"   (ofsayt pozisyonunda)
       |pay| <= sigma         -> "kil payi" (konum belirsizliği içinde)
     sigma: iki oyuncunun konum farkının belirsizliği (VAR_PLAYER_SIGMA_M * sqrt(2)).
Not: bu bir "pozisyon" göstergesidir; ofsayt ihlali için pas anı gerekir (pas anında
pozisyonda olan oyuncu oyuna karışırsa). Pas anını sistem bilmez.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config
from src.detection.player_detector import TEAM_OTHER

HYST_M = 3.0             # top karşı yarıya bu kadar girmeden hücum eden takım değişmez (yedek kural)
POSS_DIST_M = 2.0        # topa bu kadar yakın oyuncunun takımı topa sahip sayılır
POSS_MIN_FRAMES = 3      # ... en az bu kadar ardışık karede (topun yanından geçen rakip saymasın)
ON_FIELD_MARGIN_M = 0.5  # saha dışındakiler (top toplayıcı, yan hakem, yedek) hesaba girmez
SMOOTH_SEC = 0.4         # çizgi derinliği için kayan ortanca penceresi
BALL_HOLD_SEC = 1.0      # top bu kadar süre bilinmezse son bilinen konumu kullanılır


@dataclass
class OffsideState:
    attack_team: int
    defend_team: int
    goal_x: float              # savunulan kalenin x'i (0 veya FIELD_LENGTH_M)
    depth_m: float             # çizginin kale çizgisine uzaklığı
    line_x: float              # çizginin saha x'i
    source: str                # "savunmaci #id" | "top" | "orta saha"
    players: pd.DataFrame = field(default_factory=pd.DataFrame)   # player_id, x, y, pay_m, durum


from src.analytics.possession import defending_goals    # kaleciden (yoksa ortalama konumdan)


def live_offside(tracks: pd.DataFrame, ball_field: pd.DataFrame | None, fps: float,
                 sigma_player_m: float) -> dict[int, OffsideState]:
    """
    tracks: oyuncu izleri (frame, player_id, x, y, team, field_x, field_y)
    ball_field: topun saha konumu (frame, fx, fy); yoksa ofsayt hesaplanmaz.
    Dönüş: kare -> OffsideState (hesaplanamayan karelerde anahtar yok).
    """
    goals = defending_goals(tracks)
    if len(goals) != 2 or ball_field is None or not len(ball_field):
        return {}
    L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
    bf = ball_field.set_index("frame")[["fx", "fy"]]
    bf = bf[~bf.index.duplicated()]
    hold = int(BALL_HOLD_SEC * fps)
    sig = sigma_player_m * np.sqrt(2)
    # Yalnız saha içindekiler (drone 2 dk: kale çizgisinin 0.7 m gerisinde yürüyen biri bir takıma
    # atanmıştı ve "49.9 m ofsayt" görünüyordu)
    m = ON_FIELD_MARGIN_M
    tracks = tracks[tracks.field_x.between(-m, L + m) & tracks.field_y.between(-m, W + m)]
    by_frame = dict(tuple(tracks.groupby("frame")))
    team_of_goal = {gx: t for t, gx in goals.items()}

    raw: dict[int, tuple] = {}
    attack, last_ball, last_f = None, None, -10 ** 9
    owner, cand_team, cand_n = None, None, 0          # topa sahip takım (son dokunan)
    for f in sorted(by_frame):
        if f in bf.index and np.isfinite(bf.at[f, "fx"]):
            last_ball, last_f = bf.loc[f].to_numpy(float), f
        if last_ball is None or f - last_f > hold:
            continue
        bx, by = last_ball
        if not (0 <= bx <= L and 0 <= by <= W):        # top oyun dışında: ofsayt anlamsız
            continue
        P = by_frame[f]
        # topa sahip takım: topa en yakın (<= POSS_DIST_M) takımlı oyuncu, ardışık karelerde
        q = P[P.team.isin(list(goals))]
        near = None
        if len(q) and f == last_f:                      # yalnız topun bilindiği karelerde
            dist = np.hypot(q.field_x.to_numpy(float) - bx, q.field_y.to_numpy(float) - by)
            k = int(np.argmin(dist))
            if dist[k] <= POSS_DIST_M:
                near = int(q.team.iloc[k])
        if near is not None:
            cand_n = cand_n + 1 if near == cand_team else 1
            cand_team = near
            if cand_n >= POSS_MIN_FRAMES:
                owner = near
        if owner is not None:
            attack = owner
        else:
            # yedek: topun bulunduğu yarıdaki kaleyi SAVUNMAYAN takım (histerezisle)
            near_goal = 0.0 if bx < L / 2 else L
            cand = [t for t, gx in goals.items() if gx != near_goal][0]
            if attack is None or (cand != attack and abs(bx - L / 2) >= HYST_M):
                attack = cand
        defend = [t for t in goals if t != attack][0]
        gx = goals[defend]
        d = P[P.team == defend]
        if len(d) < 2:
            continue
        depth = np.abs(d.field_x.to_numpy(float) - gx)
        order = np.argsort(depth)
        line_depth, src = float(depth[order[1]]), f"savunmaci #{int(d.player_id.iloc[order[1]])}"
        if abs(bx - gx) < line_depth:
            line_depth, src = float(abs(bx - gx)), "top"
        if line_depth > L / 2:
            line_depth, src = L / 2, "orta saha"
        raw[f] = (attack, defend, gx, line_depth, src)

    if not raw:
        return {}
    # Çizgi derinliğini zamanda yumuşat (aynı hücum yönündeki ardışık karelerde)
    frames = np.array(sorted(raw))
    depths = pd.Series([raw[f][3] for f in frames], index=frames)
    teams = pd.Series([raw[f][0] for f in frames], index=frames)
    win = max(1, int(SMOOTH_SEC * fps)) | 1
    smooth = depths.groupby((teams != teams.shift()).cumsum()).transform(
        lambda s: s.rolling(win, center=True, min_periods=1).median())

    out = {}
    for f in frames:
        attack, defend, gx, _, src = raw[f]
        dep = float(smooth[f])
        sgn = 1.0 if gx == 0.0 else -1.0
        a = by_frame[f]
        a = a[a.team == attack]
        ad = np.abs(a.field_x.to_numpy(float) - gx)
        pay = dep - ad                                            # > 0: çizginin ilerisinde
        opp_half = ad < L / 2
        durum = np.where(pay > sig, "ofsayt", np.where(pay >= -sig, "kil payi", ""))
        keep = opp_half & (durum != "")
        pl = pd.DataFrame({"player_id": a.player_id.to_numpy()[keep].astype(int),
                           "x": a.x.to_numpy(float)[keep], "y": a.y.to_numpy(float)[keep],
                           "pay_m": pay[keep], "durum": durum[keep]}).sort_values("pay_m", ascending=False)
        out[int(f)] = OffsideState(attack, defend, gx, dep, gx + sgn * dep, src, pl)
    return out


def summarize(states: dict[int, OffsideState], fps: float, min_sec: float = 0.4) -> pd.DataFrame:
    """
    Potansiyel ofsayt ANLARI: en az min_sec boyunca ofsayt pozisyonunda kalan hücumcu.
    Dönüş: bas_sn, bit_sn, takim, oyuncu, en_buyuk_pay_m.
    """
    rows = []
    for f, st in states.items():
        for r in st.players[st.players.durum == "ofsayt"].itertuples():
            rows.append((f, st.attack_team, int(r.player_id), float(r.pay_m)))
    if not rows:
        return pd.DataFrame(columns=["bas_sn", "bit_sn", "takim", "oyuncu", "en_buyuk_pay_m"])
    d = pd.DataFrame(rows, columns=["frame", "takim", "oyuncu", "pay"]).sort_values(["oyuncu", "frame"])
    brk = (d.frame.diff() > int(0.5 * fps)) | (d.oyuncu != d.oyuncu.shift())
    d["run"] = brk.cumsum()
    g = d.groupby("run").agg(bas=("frame", "min"), bit=("frame", "max"), takim=("takim", "first"),
                             oyuncu=("oyuncu", "first"), en_buyuk_pay_m=("pay", "max"))
    g = g[(g.bit - g.bas) >= min_sec * fps]
    g["bas_sn"], g["bit_sn"] = g.bas / fps, g.bit / fps
    return g[["bas_sn", "bit_sn", "takim", "oyuncu", "en_buyuk_pay_m"]].sort_values("bas_sn").reset_index(drop=True)
