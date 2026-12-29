"""
Topa sahip olma, paslar ve pas ağı.

Temel soru: "top şu an kimde?"
  - Bir karede topa POSS_DIST_M'den yakın en yakın (takımı belli) oyuncu topa "dokunuyor".
  - Aynı oyuncu en az POSS_MIN_FRAMES ardışık karede dokunuyorsa top ONUN olur (yanından
    geçen ya da tek karelik ölçüm hatası sahipliği değiştirmesin).
  - Sahiplik, başka bir oyuncu topu alana kadar sürer (pas havadayken top hâlâ pasöre
    yazılır; futbol istatistiklerinde de böyle sayılır).
  - Top saha dışındayken (taç, korner, aut) top kimsenin değildir.

Bundan çıkanlar:
  - topa sahip olma yüzdesi: sahibi belli karelerin takımlara dağılımı
  - paslar: sahipliğin AYNI takımdan bir oyuncuya geçmesi (başarılı pas);
    RAKİBE geçmesi = top kaybı (pas arası / top kapma)
  - pas ağı: oyuncuların ortalama konumu (topa sahipken) + aralarındaki pas sayısı

Sınır: oyuncu kimlikleri takipteki iz numaralarıdır; iz koparsa aynı oyuncu iki düğüm
olabilir (drone'da IDF1 ~.88, yan açıda ~.78).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src.detection.player_detector import TEAM_OTHER

POSS_DIST_M = 2.0          # topa bu kadar yakın oyuncu topa dokunuyor sayılır
POSS_MIN_FRAMES = 3        # aynı oyuncu bu kadar ardışık kare dokunursa top onundur
BALL_HOLD_SEC = 1.0        # top bu kadar süre bilinmezse son bilinen konumu kullanılır
MIN_PASS_M = 3.0           # bundan kısa "pas" iki oyuncunun aynı topa üst üste dokunmasıdır, sayılmaz
PING_PONG_SEC = 1.5        # A->B'den sonra bu süre içinde B->A: ikili mücadelede sahiplik titremesi (pas değil)
MAX_PASS_SEC = 5.0         # bundan uzun süren el değiştirmeler pas sayılmaz (top bir süre kimsede değildi)
DEAD_BALL_SEC = 3.0        # top bu kadar süre DEAD_BALL_M'den az yer değiştirdiyse oyun durmuştur (ölü top)
DEAD_BALL_M = 1.0


def defending_goals(tracks: pd.DataFrame) -> dict[int, float]:
    """
    Takım -> savunduğu kalenin x'i (0 veya FIELD_LENGTH_M).
    Savunma hattının hangi kaleye yakın durduğundan (player_tracker.team_sides).
    """
    from src.tracking.player_tracker import team_sides
    return team_sides(tracks)


def frame_teams(tracks: pd.DataFrame, fps: float = 25.0, win_sec: float = 0.5) -> pd.DataFrame:
    """
    Kare düzeyinde takım: izin o anın ±win_sec çevresindeki TESPİTLERİNİN forma rengi çoğunluğu.
    İzin takımı tüm iz boyunca tek oydur; ikili mücadelede iz kısa süre rakip oyuncuya kayınca ya da
    topu süren oyuncu birkaç kare tespit edilemeyince (drone: topun yanındaki oyuncuların tespiti bir
    takımda %83, diğerinde %76) o karelerde takım yanlış kalıyor ve top "rakipte" görünüyordu.
    Yakın zamanda tespiti olmayan karelerde izin takımı; hakem / yan hakem (izin takımı "diğer") ve
    kaleci (forma rengi farklı, takımı konumdan) için her zaman izin takımı.
    """
    if "det_team" not in tracks.columns:
        return tracks
    t = tracks.sort_values(["player_id", "frame"]).copy()
    w = max(1, int(win_sec * fps))
    out = t.team.to_numpy().copy()
    for pid, g in t.groupby("player_id", sort=False):
        if not g.team.isin((0, 1)).all() or g.get("is_keeper", pd.Series(False, index=g.index)).any():
            continue
        dt = g.det_team.to_numpy()
        f = g.frame.to_numpy()
        n0 = np.cumsum(np.r_[0, dt == 0])
        n1 = np.cumsum(np.r_[0, dt == 1])
        lo = np.searchsorted(f, f - w, side="left")
        hi = np.searchsorted(f, f + w, side="right")
        c0, c1 = n0[hi] - n0[lo], n1[hi] - n1[lo]
        loc = g.index.to_numpy()
        pos = t.index.get_indexer(loc)
        local = np.where(c0 > c1, 0, np.where(c1 > c0, 1, g.team.to_numpy()))
        out[pos] = local
    t["team"] = out
    return t.sort_values(["frame", "player_id"])


def ownership(tracks: pd.DataFrame, ball_field: pd.DataFrame, fps: float) -> pd.DataFrame:
    """
    Kare başına topun sahibi.
    tracks: frame, player_id, team, field_x, field_y ; ball_field: frame, fx, fy [, status]
    Dönüş: frame, owner (oyuncu, yoksa -1), team (yoksa -1), touch (bu karede dokunan oyuncu, -1),
           touch_team, bx, by (topun o anki / son bilinen konumu), seen (top bu karede GÖRÜLDÜ:
           status "detected"; status yoksa konumu verilen her kare), dead (ölü top)
    """
    L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
    bf = ball_field.drop_duplicates("frame").set_index("frame")[["fx", "fy"]]
    t = tracks[(tracks.team != TEAM_OTHER) & tracks.field_x.notna()]
    by_frame = dict(tuple(t.groupby("frame")))
    hold = int(BALL_HOLD_SEC * fps)
    frames = range(int(tracks.frame.min()), int(tracks.frame.max()) + 1)
    rows = []
    owner = owner_team = -1
    cand, cand_n = -1, 0
    last, last_f = None, -10 ** 9
    for f in frames:
        seen = f in bf.index and np.isfinite(bf.at[f, "fx"])
        if seen:
            last, last_f = bf.loc[f].to_numpy(float), f
        if last is None or f - last_f > hold:
            rows.append((f, -1, -1, -1, -1, np.nan, np.nan))
            continue
        bx, by = last
        if not (0 <= bx <= L and 0 <= by <= W):             # top oyun dışında
            owner = owner_team = cand = -1
            cand_n = 0
            rows.append((f, -1, -1, -1, -1, bx, by))
            continue
        touch = touch_team = -1
        P = by_frame.get(f)
        if seen and P is not None and len(P):
            d = np.hypot(P.field_x.to_numpy(float) - bx, P.field_y.to_numpy(float) - by)
            k = int(np.argmin(d))
            if d[k] <= POSS_DIST_M:
                touch = int(P.player_id.iloc[k])
                tteam = touch_team = int(P.team.iloc[k])
                cand_n = cand_n + 1 if touch == cand else 1
                cand = touch
                if cand_n >= POSS_MIN_FRAMES and touch != owner:
                    owner, owner_team = touch, tteam
        rows.append((f, owner, owner_team, touch, touch_team, bx, by))
    own = pd.DataFrame(rows, columns=["frame", "owner", "team", "touch", "touch_team", "bx", "by"])
    # Ölü top: son DEAD_BALL_SEC içinde top neredeyse kıpırdamadı (korner / serbest vuruş bekleme,
    # sakatlık). Bu kareler topa sahip olma yüzdesine katılmaz (efektif oyun süresi); paslar
    # etkilenmez (duran toptan atılan korner / serbest vuruş da bir pastır).
    w = max(2, int(DEAD_BALL_SEC * fps))
    span = np.hypot(own.bx.rolling(w, min_periods=w).max() - own.bx.rolling(w, min_periods=w).min(),
                    own.by.rolling(w, min_periods=w).max() - own.by.rolling(w, min_periods=w).min())
    dead = (span < DEAD_BALL_M).to_numpy()
    # bekleme başladığı andan itibaren işaretle (pencere geriye bakar)
    start = np.zeros(len(own), bool)
    for i in np.nonzero(dead)[0]:
        start[max(0, i - w + 1):i + 1] = True
    own["dead"] = start
    seen = ball_field if "status" not in ball_field.columns else ball_field[ball_field.status == "detected"]
    own["seen"] = own.frame.isin(seen.frame)
    return own


def possession_share(own: pd.DataFrame, upto: int | None = None) -> dict[int, float]:
    """Takım -> topa sahip olma oranı (sahibi belli kareler içinde). upto: o kareye kadar."""
    o = own if upto is None else own[own.frame <= upto]
    o = o[(o.team >= 0) & ~o.get("dead", False)]
    if not len(o):
        return {}
    return (o.team.value_counts(normalize=True)).to_dict()


def passes(own: pd.DataFrame, tracks: pd.DataFrame, fps: float) -> pd.DataFrame:
    """
    Sahiplik değişimleri. Dönüş: frame (alan oyuncunun sahiplendiği kare), t_sec, from_player,
    to_player, team (pasör takımı), basarili (aynı takım), x0, y0 (pasörün son dokunuşu),
    x1, y1 (alanın ilk dokunuşu), uzunluk_m
    """
    o = own.reset_index(drop=True)
    touch = o[o.touch >= 0]
    last_touch = {}                                  # oyuncu -> (kare, x, y) son dokunuşu
    rows = []
    prev_owner, prev_team = -1, -1
    for r in o.itertuples():
        if r.touch >= 0:
            last_touch[r.touch] = (r.frame, r.bx, r.by)
        if r.owner < 0:                               # top oyun dışı / bilinmiyor: zincir kopar
            prev_owner, prev_team = -1, -1
            continue
        if r.owner != prev_owner and prev_owner >= 0 and prev_owner in last_touch:
            f0, x0, y0 = last_touch[prev_owner]
            # alanın ilk dokunuşu: sahiplenmeden önceki POSS_MIN_FRAMES karelik koşu
            f1 = r.frame - POSS_MIN_FRAMES + 1
            x1, y1 = r.bx, r.by
            if r.owner in last_touch:
                _, x1, y1 = last_touch[r.owner]
            dt = (f1 - f0) / fps
            length = float(np.hypot(x1 - x0, y1 - y0))
            if 0 <= dt <= MAX_PASS_SEC and length >= MIN_PASS_M:
                rows.append((r.frame, r.frame / fps, prev_owner, int(r.owner), prev_team,
                             prev_team == r.team, x0, y0, x1, y1, length))
        prev_owner, prev_team = r.owner, r.team
    ps = pd.DataFrame(rows, columns=["frame", "t_sec", "from_player", "to_player", "team", "basarili",
                                     "x0", "y0", "x1", "y1", "uzunluk_m"])
    return drop_ping_pong(ps)


def drop_ping_pong(ps: pd.DataFrame, max_sec: float = None) -> pd.DataFrame:
    """
    "Pinpon" el değiştirmeleri atılır: A->B ve hemen ardından (<= PING_PONG_SEC) B->A. İkili mücadelede top
    iki oyuncunun ayağı arasında kalınca sahiplik gidip geliyor ve haritada aynı yerde zikzak çizen sahte
    paslar oluşuyordu (drone dev: yanlış pasların %29'u pinpon, doğru pasların %2'si).
    """
    max_sec = PING_PONG_SEC if max_sec is None else max_sec
    if len(ps) < 2:
        return ps
    drop = np.zeros(len(ps), bool)
    a, b, t = ps.from_player.to_numpy(), ps.to_player.to_numpy(), ps.t_sec.to_numpy()
    for i in range(len(ps) - 1):
        if a[i + 1] == b[i] and b[i + 1] == a[i] and t[i + 1] - t[i] <= max_sec:
            drop[i] = drop[i + 1] = True
    return ps[~drop].reset_index(drop=True)


def pass_network(ps: pd.DataFrame, own: pd.DataFrame, tracks: pd.DataFrame, team: int,
                 upto: int | None = None, min_edge: int = 1):
    """
    Bir takımın pas ağı: düğümler = oyuncuların topa sahipken ortalama konumu (yoksa genel
    ortalama) ve kaç kez topa sahip olduğu; kenarlar = iki oyuncu arası başarılı pas sayısı.
    Dönüş: (düğümler DataFrame: player_id, x, y, n ; kenarlar DataFrame: a, b, n)
    """
    p = ps[ps.basarili & (ps.team == team)]
    if upto is not None:
        p = p[p.frame <= upto]
    e = p.assign(a=np.minimum(p.from_player, p.to_player), b=np.maximum(p.from_player, p.to_player))
    edges = e.groupby(["a", "b"]).size().rename("n").reset_index()
    edges = edges[edges.n >= min_edge]
    ids = sorted(set(edges.a) | set(edges.b))
    o = own if upto is None else own[own.frame <= upto]
    t = tracks[tracks.player_id.isin(ids)]
    if upto is not None:
        t = t[t.frame <= upto]
    mean_pos = t.groupby("player_id")[["field_x", "field_y"]].mean()
    n_pass = pd.concat([p.from_player, p.to_player]).value_counts()
    nodes = pd.DataFrame({"player_id": ids,
                          "x": [mean_pos.field_x.get(i, np.nan) for i in ids],
                          "y": [mean_pos.field_y.get(i, np.nan) for i in ids],
                          "n": [int(n_pass.get(i, 0)) for i in ids]})
    return nodes.dropna(), edges


# ---------------------------------------------------------------------------
# Şutlar
# ---------------------------------------------------------------------------
# Eşikler 36 aday anın ELLE (gerçek görüntüyle) etiketlenmesiyle seçildi (data/labels/sut_etiketleri.csv):
# gerçek şutlar hız >= 11.4 m/s, mesafe <= 20 m, açı >= 17 derece, hedef sapması <= 7.1 m, uçuş kale
# çizgisine <= 7.4 m kala bitiyor; şut olmayanlar açı (orta 2-4), mesafe (uzun top 31-45 m), sapma (yana
# pas >= 10.7 m) ya da sonuç (kısa kalan / arkadaşa giden top) ile ayrılıyor.
SHOT_MIN_SPEED_MPS = 10.0     # şut: top en az bu hızla gidiyor
SHOT_MIN_FRAMES = 3           # ... en az bu kadar ardışık karede ve aynı yöne (tek karelik takip sıçraması değil)
SHOT_MAX_SPEED_MPS = 40.0     # bundan hızlı "top" fiziksel değil (takip sıçraması); en sert şutlar ~35 m/s
SHOT_MAX_DIST_M = 30.0        # çıkış noktası kale MERKEZİNE en fazla bu kadar uzak (gerçek uzaklık)
SHOT_MIN_ANGLE_DEG = 9.0      # çıkış noktasından kale ağzı en az bu açıyla görünmeli (kenardan ortalar 2-8
                              # derece, ceza sahası köşesinden şut ~10)
SHOT_MOUTH_MARGIN_M = 4.0     # gidiş doğrusu kale ağzının bu kadar dışına kadar kale çizgisini kesiyor
SHOT_OUTCOME_SEC = 3.0        # şutun uçuşu en fazla bu kadar izlenir
SHOT_TURN_DEG = 40.0          # uçuş, top vuruş yönünden bu kadar saptığında biter (dokunuldu / sektirildi)
SHOT_STOP_MPS = 3.0           # ... ya da bu hızın altına düştüğünde (tutuldu / durdu)
SHOT_END_ZONE_M = 8.0         # uçuş kale çizgisine bu kadar yakında rakipte biterse "kurtarıldı" (kaleci /
                              # altı pas çevresinde blok); daha uzakta biten top şut sayılmaz (araya girilen pas)
SHOT_SPEED_WIN = 3            # hız bu kadar karelik farktan
SHOT_ONSET_RATIO = 0.6        # VURUŞ ANI: vuruştan önceki hız, sonrakinin bu oranından düşük olmalı ...
SHOT_ONSET_TURN_DEG = 30.0    # ... ya da top bu kadar yön değiştirmiş olmalı (uzun topun uçuşunun ortası
                              # 30 m çizgisine girince "vuruş" sanılıyordu)
SHOT_REFRACTORY_SEC = 2.0     # iki şut arası en az


def goal_angle_deg(x: float, y: float, gx: float) -> float:
    """(x, y) noktasından gx'teki kale ağzının görüş açısı (derece)."""
    half = config.GOAL_WIDTH_M / 2
    W = config.FIELD_WIDTH_M
    dx = abs(gx - x)
    a1 = np.arctan2(W / 2 + half - y, dx)
    a2 = np.arctan2(W / 2 - half - y, dx)
    return float(np.degrees(abs(a1 - a2)))


def _shot_flight(o: pd.DataFrame, i: int, gx: float, tm: int, fps: float):
    """
    Şut adayının UÇUŞU ve SONUCU (i: vuruş karesi). Top, vuruştaki yönünden SHOT_TURN_DEG'den
    fazla saptığı, SHOT_STOP_MPS'nin altına yavaşladığı ya da bir çizgiyi geçtiği ana kadar izlenir
    (en fazla SHOT_OUTCOME_SEC). Sonuç, uçuşun BİTTİĞİ yere göre verilir; uçuş sırasında yanından
    geçilen oyuncular sonucu belirlemez (ilk sürüm "ilk sahiplenen"e bakıyordu: gol şutu, vuruştan
    hemen sonra şutçuyu kapatan savunmacının 2 m yakınından geçtiği için "kurtarıldı" sayılmıştı).
      "kaleye"       kale çizgisini kale ağzından geçti (gol ya da çizgide kurtarış)
      "aut"          kale çizgisini kale ağzının dışından geçti (ıska)
      "taca"         yan çizgiyi geçti
      "kurtarildi"   kale bölgesinde (kale çizgisine <= SHOT_END_ZONE_M) RAKİBE ulaştı (kaleci / blok)
      "arkadasa"     uçuş bir TAKIM ARKADAŞINDA bitti (pas)
      "kisa"         uçuş kale bölgesine ulaşmadan bitti (rakip araya girdi / top durdu)
      "belirsiz"     top kayboldu
    Dönüş: (sonuç, bitiş x, bitiş y)
    """
    L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
    half = config.GOAL_WIDTH_M / 2
    n = int(SHOT_OUTCOME_SEC * fps)
    k = SHOT_SPEED_WIN
    bx, by = o.bx.to_numpy(float), o.by.to_numpy(float)
    d0 = np.array([bx[min(len(o) - 1, i + k)] - bx[i], by[min(len(o) - 1, i + k)] - by[i]])
    d0 = d0 / (np.linalg.norm(d0) + 1e-9)
    end = None
    for j in range(i + 1, min(len(o) - k, i + n)):
        if not (np.isfinite(bx[j]) and np.isfinite(bx[j + k])):
            return "belirsiz", np.nan, np.nan
        if (gx == L and bx[j] >= L) or (gx == 0.0 and bx[j] <= 0.0):
            return ("kaleye" if abs(by[j] - W / 2) <= half + 0.5 else "aut"), bx[j], by[j]
        if by[j] < 0 or by[j] > W:
            return "taca", bx[j], by[j]
        v = np.array([bx[j + k] - bx[j], by[j + k] - by[j]]) * fps / k
        sp = np.linalg.norm(v)
        if j - i >= SHOT_MIN_FRAMES and (sp < SHOT_STOP_MPS or
                                         np.degrees(np.arccos(np.clip(v @ d0 / (sp + 1e-9), -1, 1))) > SHOT_TURN_DEG):
            end = j
            break
    if end is None:
        return "belirsiz", np.nan, np.nan
    ex, ey = bx[end], by[end]
    # uçuşun bittiği yerde topa dokunan (bitişten sonraki 0.4 sn içinde)
    tt = o.touch_team.to_numpy()[end:min(len(o), end + int(0.4 * fps))]
    tt = tt[tt >= 0]
    who = int(tt[0]) if len(tt) else -1
    if who == tm:
        return "arkadasa", ex, ey
    if abs(gx - ex) <= SHOT_END_ZONE_M:
        return "kurtarildi", ex, ey
    return "kisa", ex, ey


SHOT_OUTCOMES = ("kaleye", "aut", "kurtarildi")      # şut sayılan sonuçlar


def shots(own: pd.DataFrame, fps: float, goals: dict[int, float], all_candidates: bool = False) -> pd.DataFrame:
    """
    Şutlar (sahiplik tablosundaki top konumundan). goals: takım -> savunduğu kale x'i.
    Şut = top >= SHOT_MIN_FRAMES kare >= SHOT_MIN_SPEED_MPS ve aynı yönde gidiyor, gidiş doğrusu
    kale ağzının yakınından kale çizgisini kesiyor, çıkış noktası şut bölgesinde (kale merkezine
    <= SHOT_MAX_DIST_M ve kale açısı >= SHOT_MIN_ANGLE_DEG) ve SONUCU kaleye / aut / kurtarıldı
    (takım arkadaşına ulaşan ya da taca giden top şut değildir).
    Şut, hedef kaleye hücum eden takıma yazılır (şut anında topa en yakın oyuncu çoğu zaman
    şutçuyu kapatan savunmacıdır). all_candidates: eleme nedenleriyle birlikte tüm adaylar.
    Dönüş: frame, t_sec, oyuncu, team, x, y, hiz_mps, hedef_y, isabet (gidiş kale ağzına),
    mesafe_m, aci_deg, sonuc, bitis_x, bitis_y [, neden]
    """
    L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
    half = config.GOAL_WIDTH_M / 2
    o = own.reset_index(drop=True)
    x, y = o.bx.to_numpy(float), o.by.to_numpy(float)
    k = SHOT_SPEED_WIN
    vx = np.full(len(o), np.nan)
    vy = np.full(len(o), np.nan)
    vx[:-k] = (x[k:] - x[:-k]) * fps / k
    vy[:-k] = (y[k:] - y[:-k]) * fps / k
    speed = np.hypot(vx, vy)
    attack_goal = {t: (L if gx == 0.0 else 0.0) for t, gx in goals.items()}   # takım -> hücum ettiği kale
    rows, last = [], -10 ** 9
    owner_hist = o.owner.to_numpy()
    team_hist = o.team.to_numpy()
    seen = o["seen"].to_numpy() if "seen" in o.columns else np.ones(len(o), bool)
    for i in range(len(o)):
        if not np.isfinite(speed[i]) or speed[i] < SHOT_MIN_SPEED_MPS or i - last < SHOT_REFRACTORY_SEC * fps:
            continue
        if not np.isfinite(vx[i]) or vx[i] == 0:
            continue
        ib = i - SHOT_SPEED_WIN                         # vuruş anı mı: önceki hareket yavaş ya da başka yöne
        if ib >= 0 and np.isfinite(speed[ib]) and speed[ib] >= SHOT_ONSET_RATIO * speed[i]:
            cosang = (vx[ib] * vx[i] + vy[ib] * vy[i]) / (speed[ib] * speed[i] + 1e-9)
            if np.degrees(np.arccos(np.clip(cosang, -1, 1))) < SHOT_ONSET_TURN_DEG:
                continue
        seg = slice(i, i + SHOT_MIN_FRAMES)
        # vuruş GÖRÜLMÜŞ olmalı: tahminle doldurulan aralık (iz başka bir nesneye sıçrayıp arası düz çizgiyle
        # doldurulunca) hızlı bir şut gibi görünüyordu (drone 4:30 kaleciye, 9:30 kale arkasındaki yedek toplara)
        if not seen[i:i + SHOT_MIN_FRAMES + SHOT_SPEED_WIN].all():
            continue
        if (len(speed[seg]) < SHOT_MIN_FRAMES or not np.all(speed[seg] >= SHOT_MIN_SPEED_MPS)
                or np.any(speed[seg] > SHOT_MAX_SPEED_MPS)
                or not np.all(np.sign(vx[seg]) == np.sign(vx[i]))):
            continue
        gx = L if vx[i] > 0 else 0.0
        tms = [t for t, g in attack_goal.items() if g == gx]
        if not tms:
            continue
        tm = tms[0]
        ty = y[i] + vy[i] * (gx - x[i]) / vx[i]          # kale çizgisini kestiği y
        if abs(ty - W / 2) > half + SHOT_MOUTH_MARGIN_M:
            continue
        dist = float(np.hypot(gx - x[i], W / 2 - y[i]))
        ang = goal_angle_deg(x[i], y[i], gx)
        reason = ""
        if dist > SHOT_MAX_DIST_M:
            reason = "uzak"
        elif ang < SHOT_MIN_ANGLE_DEG:
            reason = "dar aci"
        outcome, ex, ey = _shot_flight(o, i, gx, tm, fps)
        if not reason and outcome not in SHOT_OUTCOMES:
            reason = outcome
        if reason and not all_candidates:
            continue
        # şutçu: son 1 sn içinde topa sahip olan, hücum eden takımdan son oyuncu (yoksa -1)
        j, shooter = i, -1
        while j >= 0 and i - j < fps:
            if team_hist[j] == tm and owner_hist[j] >= 0:
                shooter = int(owner_hist[j])
                break
            j -= 1
        rows.append((int(o.frame[i]), o.frame[i] / fps, shooter, tm, x[i], y[i], float(speed[i]),
                     float(ty), bool(abs(ty - W / 2) <= half), dist, ang, outcome, ex, ey, reason))
        if not reason or all_candidates:
            last = i                                    # aynı vuruşun sonraki kareleri yeni aday değil
    df = pd.DataFrame(rows, columns=["frame", "t_sec", "oyuncu", "team", "x", "y", "hiz_mps", "hedef_y",
                                     "isabet", "mesafe_m", "aci_deg", "sonuc", "bitis_x", "bitis_y", "neden"])
    return df if all_candidates else df.drop(columns="neden")
