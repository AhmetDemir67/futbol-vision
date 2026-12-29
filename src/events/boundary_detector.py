"""
Top oyun dışı olayları: taç / korner / aut / gol (Adım 8).

Girdi: topun kare kare saha konumu (metre). Yöntem bir durum makinesidir:

  OYUNDA  --(top sahanın OUT_MARGIN metre dışına çıktı ve orada en az MIN_OUT
             saniye kaldı / ya da çizginin EDGE metre yakınında kaybolup en az
             MIN_OUT saniye görünmedi)-->  OLAY  --(top en az REENTRY saniye
             sahanın içinde)-->  OYUNDA

Olay anında çıkış noktası, topun son içeride ve ilk dışarıda görüldüğü
konumlar arasındaki doğru parçasının saha sınırını kestiği noktadır:
  - yan çizgi (y = 0 / 68)                    -> TAÇ
  - kale çizgisi (x = 0 / 105), direkler arası -> GOL      (goal_detector)
  - kale çizgisi, direklerin dışı              -> KORNER veya AUT (son dokunan takıma göre)

Sınırlama: homografi zemin düzleminde geçerli olduğundan havadaki top (yan
açıda uzun toplar) zemine izdüşümünde saha dışına "çıkmış" görünebilir;
kısa süreli çıkışları elemek için MIN_OUT kullanılır.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

import config
from src.events.goal_detector import classify_goal_line_crossing, in_goal_net

THROW_IN, GOAL, CORNER, GOAL_KICK, CORNER_OR_KICK = "TAÇ", "GOL", "KORNER", "AUT", "KORNER/AUT"


def _crossing(p_in: np.ndarray, p_out: np.ndarray) -> tuple[str, np.ndarray]:
    """İçerideki ve dışarıdaki iki nokta arasında hangi sınır çizgisi, nerede geçildi."""
    L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
    d = p_out - p_in
    best = None
    for line, axis, val in (("y0", 1, 0.0), ("yW", 1, W), ("x0", 0, 0.0), ("xL", 0, L)):
        if abs(d[axis]) < 1e-9:
            continue
        t = (val - p_in[axis]) / d[axis]
        if 0 <= t <= 1 and (best is None or t < best[0]):
            best = (t, line)
    if best is None:     # iki nokta da dışarıda (top görünmezken çıktı): en yakın çizgi
        dist = {"y0": abs(p_out[1]), "yW": abs(p_out[1] - W), "x0": abs(p_out[0]), "xL": abs(p_out[0] - L)}
        line = min(dist, key=dist.get)
        return line, np.clip(p_out, [0, 0], [L, W])
    t, line = best
    return line, p_in + t * d


def _kickoff(i: int, fx, fy, valid, n: int, reentry: int) -> int:
    """Golden sonra topun orta noktada (başlama vuruşu) görüldüğü ilk an."""
    c = np.array([config.FIELD_LENGTH_M / 2, config.FIELD_WIDTH_M / 2])
    run = 0
    for k in range(i, n):
        near = valid[k] and np.hypot(fx[k] - c[0], fy[k] - c[1]) <= config.EVENT_KICKOFF_RADIUS_M
        run = run + 1 if near else 0
        if run >= reentry // 2:
            return k
    return n


def _reentry(i: int, p_exit: np.ndarray, inside, fx, fy, n: int, reentry: int, restart: int) -> int:
    """
    Top içeride olmadığı i. kareden sonra oyunun yeniden başladığı kare.

    Top sahaya ancak iki yoldan dönebilir:
      - çıktığı yerin yakınından (<= EVENT_REENTRY_NEAR_M; taç orada atılır,
        havadaki topun izdüşümü de hemen yakına iner) ya da
      - en az `restart` kare sonra (aut/korner başka noktadan yapılır)
    ve her iki durumda da `reentry` kare boyunca içeride görülmelidir.
    Top çizgiden çıkar çıkmaz sahanın 20-30 m içinde "görülmesi" fiziksel olarak
    mümkün değildir: takip o sırada sahte bir adaya (oyuncu forması vb.) atlamıştır.
    """
    run = 0
    for k in range(i, n):
        if not inside[k]:
            run = 0
            continue
        if run == 0:
            # Yakınlık/süre şartı sadece dönüşün İLK karesinde: top geri döndükten sonra
            # sahanın içine ilerleyip çıkış noktasından uzaklaşabilir
            near = np.hypot(fx[k] - p_exit[0], fy[k] - p_exit[1]) <= config.EVENT_REENTRY_NEAR_M
            if not (near or k - i >= restart):
                continue
        run += 1
        if run >= reentry:
            return k - run + 1
    return n


def detect_events(frames: np.ndarray, fx: np.ndarray, fy: np.ndarray, fps: float,
                  last_touch_team=None, defending_team=None,
                  min_out_sec: float = config.EVENT_MIN_OUT_SEC,
                  out_margin: float = config.EVENT_OUT_MARGIN_M,
                  edge_m: float = config.EVENT_EDGE_M,
                  reentry_sec: float = config.EVENT_REENTRY_SEC,
                  min_in_sec: float = config.EVENT_MIN_IN_SEC,
                  at_border: Optional[np.ndarray] = None,
                  far_line: Optional[str] = None,
                  above_far: Optional[np.ndarray] = None) -> pd.DataFrame:
    """
    frames, fx, fy: topun kare no ve saha konumu (bilinmiyorsa NaN).
    last_touch_team(frame) -> takım veya None; defending_team(goal_x) -> kaleyi savunan takım.
    at_border: kare başına, top görüntünün KENARINDA mı (kadrajdan çıkıyor). Böyle bir
    yerde kaybolan top "çizgi yakınında kayboldu = dışarı çıktı" sayılmaz: kadrajdan
    çıkmıştır, sahadan değil. (Yan açıda yakın yan çizgi görüntünün alt kenarında;
    top oraya gidince görünmez oluyor ve sahte TAÇ üretiliyordu: 2 dk'da 8 sahte olay.)
    Dönüş: DataFrame [frame, t_sec, event, line, x, y, detail]
    """
    L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
    n = len(frames)
    valid = ~(np.isnan(fx) | np.isnan(fy))
    inside = valid & (fx >= -out_margin) & (fx <= L + out_margin) & (fy >= -out_margin) & (fy <= W + out_margin)
    # Çizginin çok ötesinde görünen top (zemine izdüşümü) büyük olasılıkla havadadır:
    # gerçek oyun dışı top çizginin birkaç metre dışında kalır. Böyle kareler bilinmiyor sayılır.
    over = np.maximum.reduce([-fx, fx - L, -fy, fy - W])
    valid = valid & ~(~inside & (over > config.EVENT_MAX_OVERSHOOT_M))
    outside = valid & ~inside
    min_out, reentry, min_in = int(min_out_sec * fps), int(reentry_sec * fps), int(min_in_sec * fps)

    events = []
    in_play, in_run, last_in = False, 0, None
    i = 0
    while i < n:
        if inside[i]:
            in_run += 1
            last_in = i
            if not in_play and in_run >= (min_in if not events else reentry):
                in_play = True
            i += 1
            continue
        in_run = 0 if valid[i] else in_run
        if not in_play or last_in is None:
            i += 1
            continue
        # Top içeride değil: dışarıda mı, yoksa çizgi yakınında mı kayboldu?
        p_in = np.array([fx[last_in], fy[last_in]])
        near_edge = min(p_in[1], W - p_in[1], p_in[0], L - p_in[0]) <= edge_m
        if at_border is not None and at_border[last_in]:
            near_edge = False
        j = _reentry(i, p_in, inside, fx, fy, n, reentry, int(config.EVENT_RESTART_SEC * fps))
        gone = j - i                                             # oyuna dönene kadar geçen kare
        first_out = next((k for k in range(i, j) if outside[k]), None)
        # Havadaki top: zemine izdüşümü çizginin ÇOK ötesine fırlar (yan açıda uzak kenarda
        # -64 m, -493 m); gerçek çıkışta top çizginin birkaç metre dışında kalır (taç atanın
        # elindeki top bile ~10-15 m). Böyle bir "çıkış" olay değildir.
        # Fiziksel olarak imkânsız çıkış: son saha içi konumdan ilk dışarı konuma hız
        # > EVENT_MAX_EXIT_SPEED_MPS ise top çıkmamış, TAKİP başka bir nesneye sıçramıştır
        # (yan açıda 0.5 sn'de 50-100 m öteye: tel örgü, saha dışı yedek top, arka plandaki kişi).
        # Hız, topun AŞTIĞI ÇİZGİYE uzaklığından (dışarıdaki izdüşüm noktasına değil): kameraya
        # yakın taç atanın elindeki top görüntüden taşıp çok uzağa izdüşse de çizgiye 2 m'dir.
        # Ağın içine düşen çıkış muaf (ağdaki top golün en güçlü kanıtı).
        # Kale AĞZININ önünden kale çizgisini geçen çıkış da muaf: şut hızlıdır ve takip topu tam
        # orada kaybeder (yan açı gol klibinde takip, gol öncesi başka nesnedeydi). Sahte olayların
        # hepsi yan çizgilerde ya da ağızdan uzakta (ör. ağzın 15 m yanında sahte korner).
        # (Denenen, geri alınan: "ağ gözcüsü kanıtı varsa gol say" — yan açıda ağda gol dışında da
        # adaylar görülüyor, videonun 0.3. sn'sinde sahte gol üretip sonraki tüm olayları yuttu.)
        if first_out is not None and not in_goal_net([fx[first_out]], [fy[first_out]])[0]:
            ox, oy = fx[first_out], fy[first_out]
            beyond = {"y0": -oy, "yW": oy - W, "x0": -ox, "xL": ox - L}
            side = max(beyond, key=beyond.get)
            mouth = side in ("x0", "xL") and abs(oy - W / 2) <= config.GOAL_WIDTH_M / 2 + config.EVENT_MOUTH_MARGIN_M
            to_line = {"y0": p_in[1], "yW": W - p_in[1], "x0": p_in[0], "xL": L - p_in[0]}[side]
            v = max(to_line, 0.0) / (max(1, first_out - last_in) / fps)
            if v > config.EVENT_MAX_EXIT_SPEED_MPS and not mouth:
                first_out, near_edge = None, False
            # Çıkış GÖRÜLMELİ: top çizgiden uzakta (> EVENT_UNSEEN_EXIT_M) son kez görülüp uzun süre
            # (> EVENT_UNSEEN_EXIT_SEC) kaybolduktan sonra dışarıda bulunuyorsa takip başka bir nesneye
            # (saha dışında yerde duran yedek top) atlamıştır (drone 2 dk 13.6 sn sahte taç: son içeride
            # çizgiye 38 m, 5.4 sn görünmedi; gerçek çıkışların hepsi < 1 m ve < 0.5 sn).
            elif ((first_out - last_in) / fps > config.EVENT_UNSEEN_EXIT_SEC
                  and to_line > config.EVENT_UNSEEN_EXIT_M and not mouth):
                first_out, near_edge = None, False
        # Sadece KAMERAYA UZAK yan çizgide (havadaki topun izdüşümü kameradan uzaklaşır; yakın
        # çizginin ötesine fırlamaz — orada taç atanın kameraya yakın elindeki top görüntü
        # dışına taşıp izdüşümü 50-190 m ötede gösteriyordu, gerçek taçtı) ve sadece çıkışın
        # ilk 1 sn'sinde (taçta top birkaç sn sonra havaya atılır; o atış sayılmamalı).
        # Görüntüde uzak çizginin ÜSTÜNE çıkan top (zemin düzleminde değil) de havadadır:
        # konumu bilinmiyor ama "kayboldu = dışarı çıktı" da sayılmaz.
        if above_far is not None and above_far[i:min(j, i + int(fps))].any():
            first_out, near_edge = None, False
        if far_line is not None:
            k1 = min(j, i + int(fps))
            m1 = valid[i:k1] & ~inside[i:k1]
            beyond = (-fy[i:k1] if far_line == "y0" else fy[i:k1] - W)[m1]
            if len(beyond) and beyond.max() > config.EVENT_AIRBORNE_OVERSHOOT_M:
                first_out, near_edge = None, False
        if gone >= min_out and (first_out is not None or near_edge):
            if first_out is not None:
                line, cp = _crossing(p_in, np.array([fx[first_out], fy[first_out]]))
            else:                                                # görünmezken çıktı
                dist = {"y0": p_in[1], "yW": W - p_in[1], "x0": p_in[0], "xL": L - p_in[0]}
                line = min(dist, key=dist.get)
                cp = p_in.copy()
            f_ev = int(frames[first_out if first_out is not None else i])
            # "Top ağda": çıkıştan sonra top kale ağının içinde görülüyorsa gol. Havadan
            # gelen şutta çizgiyi geçiş noktası (zemine izdüşüm) yanlış olabilir, ama ağdaki
            # top zemindedir ve konumu doğrudur.
            win = slice(i, min(j, i + int(3 * fps)))
            net = in_goal_net(fx[win], fy[win]) & valid[win]
            if net.sum() >= config.EVENT_IN_NET_SEC * fps:
                k0 = i + int(np.argmax(net))
                kind, detail = GOAL, "top ağda görüldü"
                line = "x0" if fx[k0] < config.FIELD_LENGTH_M / 2 else "xL"
                cp = np.array([0.0 if line == "x0" else L, fy[k0]])
            elif line in ("y0", "yW"):
                kind, detail = THROW_IN, ""
            else:
                goal_x = 0.0 if line == "x0" else L
                team = last_touch_team(int(frames[last_in])) if last_touch_team else None
                defend = defending_team(goal_x) if defending_team else None
                kind, detail = classify_goal_line_crossing(cp[1], team, defend)
            events.append((f_ev, f_ev / fps, kind, line, round(float(cp[0]), 1), round(float(cp[1]), 1), detail))
            in_play = False
            if kind == GOAL:
                # Golden sonra oyun ancak orta noktadan başlama vuruşuyla başlar: top
                # ağdan alınıp taşınırken tekrar ağda/dışarıda görülmesi yeni olay değildir
                j = _kickoff(j, fx, fy, valid, n, reentry)
        i = j
    return pd.DataFrame(events, columns=["frame", "t_sec", "event", "line", "x", "y", "detail"])


def ball_ground_points(px: np.ndarray, field_model) -> np.ndarray:
    """
    Topun görüntü MERKEZİ yerine zemine DEĞDİĞİ nokta (merkezin bir yarıçap altı).
    Homografi zemin içindir; yan açıda uzak kenarda 1 px ~ 1 m olduğundan merkezi
    yansıtmak topu 1-2 m geriye atar (ör. ağdaki top ağın arkasında görünür).
    Yarıçap, o noktada 22 cm'lik topun homografiden hesaplanan görüntü boyutudur.
    """
    px = np.asarray(px, float).reshape(-1, 2)
    p = field_model.to_field(px)
    a = field_model.to_image(p - [0, 0.11])
    b = field_model.to_image(p + [0, 0.11])
    r = 0.5 * np.linalg.norm(a - b, axis=1) * config.BALL_BBOX_TO_REAL
    return px + np.c_[np.zeros(len(px)), r]


def airborne_frames(track: pd.DataFrame, candidates: dict, field_model, ratio: float) -> np.ndarray:
    """
    Havadaki top ipucu (tek kamera, perspektif): top zemindeyse görünen boyutu,
    zemine izdüşüm noktasında 22 cm'lik topun beklenen boyutuna yakındır. Havadaki
    top kameraya izdüşümünden daha yakın olduğu için beklenenden BÜYÜK görünür
    (ör. orta sahada havada olup uzak çizginin üstünde görünen uzun top).
    Görünen boyut takibin seçtiği adaydan alınır. İki kameranın GT'siyle ölçüldü
    (yan açı, uzak bölge): oran > 4 iken yerdeki topların %0'ı, havadakilerin ~%40'ı işaretlenir.
    """
    t = track.sort_values("frame")
    air = np.zeros(len(t), bool)
    for k, (f, x, y, st) in enumerate(zip(t.frame, t.x, t.y, t.status)):
        if st != "detected" or np.isnan(x):
            continue
        c = min(candidates.get(int(f), []), key=lambda c: np.hypot(c.x - x, c.y - y), default=None)
        if c is None or np.hypot(c.x - x, c.y - y) > 3:
            continue
        p = field_model.to_field(np.array([[x, y]]))[0]
        a, b = field_model.to_image(np.array([p - [0.11, 0], p + [0.11, 0]]))
        air[k] = c.diameter / max(np.linalg.norm(a - b), 1e-3) > ratio
    return air


def net_occupancy(candidates: dict, field_model) -> dict[str, np.ndarray]:
    """
    Kare başına: iki kalenin ağında (sol "x0" / sağ "xL") top ADAYI var mı.
    Merkez VEYA zemine değme noktası ağdaysa sayılır (yan açıda değme noktası topu
    ~1 m geri atıp ağ derinliğinin dışına düşürebiliyor; dedektör merkezi kullanıyor).
    """
    n = max(candidates) + 1 if candidates else 0
    occ = {"x0": np.zeros(n, bool), "xL": np.zeros(n, bool)}
    for f, cs in candidates.items():
        if not cs:
            continue
        px = np.array([[c.x, c.y] for c in cs])
        F = field_model.to_field(px)
        G = field_model.to_field(ball_ground_points(px, field_model))
        net = in_goal_net(F[:, 0], F[:, 1]) | in_goal_net(G[:, 0], G[:, 1])
        left = F[:, 0] < config.FIELD_LENGTH_M / 2
        occ["x0"][f], occ["xL"][f] = bool((net & left).any()), bool((net & ~left).any())
    return occ


def refine_goal_times(ev: pd.DataFrame, occ: dict[str, np.ndarray], fps: float,
                      max_back_sec: float = config.NET_BACKTRACK_SEC,
                      max_gap_sec: float = config.NET_GAP_SEC) -> pd.DataFrame:
    """
    "Ağ gözcüsü" sadece ZAMAN düzeltir: takip bir GOL bulduğunda, o kalenin ağında top
    adayının kesintisiz (en fazla max_gap_sec'lik boşluklarla) görüldüğü zincir geriye
    doğru izlenir; zincirin ilk karesi = topun ağa girdiği an.
    NEDEN: yan açı gol klibinde takip, kalenin arkasında yürüyen birine kilitlendiği
    için golü 7 sn geç buluyordu; oysa uzak ağdaki ~6 px'lik top, ağ örgüsünün
    arkasında ARALIKLI da olsa (saniyede %4-%32 kare) görünüyordu.
    Gözcü kendi başına gol İLAN ETMEZ: denendi, kale çizgisinde duran kalecinin
    çorabı / eldiveni "ağda top" sayılıp sahte gol üretti.
    """
    ev = ev.copy()
    gap, back = int(max_gap_sec * fps), int(max_back_sec * fps)
    for i in ev.index[ev.event == GOAL]:
        side = ev.at[i, "line"]
        o = occ.get(side)
        f = int(ev.at[i, "frame"])
        if o is None or not len(o):
            continue
        # Ağ golden bağımsız da sık "dolu" görünüyorsa (drone: tepeden ağ örgüsü / direkler
        # top gibi, gol öncesi saniyede %24-48) zincir anlamsız: takibin zamanı korunur
        if o.mean() > config.NET_MAX_BASELINE:
            continue
        hits = np.nonzero(o[max(0, f - back):min(len(o), f + int(fps))])[0] + max(0, f - back)
        if not len(hits):
            continue
        # sondan geriye: boşluğu gap'i aşmayan zincir
        k = len(hits) - 1
        while k > 0 and hits[k] - hits[k - 1] <= gap:
            k -= 1
        start = int(hits[k])
        if start < f:
            ev.loc[i, ["frame", "t_sec"]] = [start, start / fps]
            ev.loc[i, "detail"] = (str(ev.at[i, "detail"]) + " + ağ gözcüsü (zaman)").strip(" +")
            # topun ağa girişi ile takibin fark ettiği an arasındaki başka olaylar (iz başka
            # nesnedeyken üretilmiş taç / korner) silinir
            between = ev[(ev.frame >= start) & (ev.frame <= f) & (ev.index != i)]
            ev = ev.drop(between.index)
    return ev.sort_values("frame").reset_index(drop=True)


def snap_ball_to_net(track: pd.DataFrame, candidates: dict, field_model, events: pd.DataFrame,
                     fps: float, max_sec: float = config.NET_BACKTRACK_SEC) -> pd.DataFrame:
    """
    Ağ gözcüsü bir golün zamanını düzelttiyse, golden sonra takip topu ağda bulana kadar
    (en fazla max_sec) iz, ağdaki top adayına taşınır: görülen karelerde "görüldü",
    aradakilerde doğrusal "tahmin". Olay doğru olsa da ekranda top işareti gol anında
    kalenin arkasındaki yürüyen kişiyi gösteriyordu.
    """
    from src.events.goal_detector import in_goal_net

    goals = events[(events.event == GOAL) & events.detail.astype(str).str.contains("ağ gözcüsü")]
    if goals.empty:
        return track
    t = track.set_index("frame").copy()
    for g in goals.itertuples():
        left = g.line == "x0"
        hits = {}
        for f in range(int(g.frame), int(g.frame + max_sec * fps)):
            if f in t.index and t.at[f, "status"] in ("detected", "held") and np.isfinite(t.at[f, "x"]):
                F = field_model.to_field(np.array([[t.at[f, "x"], t.at[f, "y"]]]))
                if in_goal_net(F[:, 0], F[:, 1])[0]:
                    break                                          # takip topu ağda buldu
            cs = candidates.get(f, [])
            if cs:
                px = np.array([[c.x, c.y] for c in cs])
                F = field_model.to_field(px)
                G = field_model.to_field(ball_ground_points(px, field_model))
                m = (in_goal_net(F[:, 0], F[:, 1]) | in_goal_net(G[:, 0], G[:, 1]))                     & ((F[:, 0] < config.FIELD_LENGTH_M / 2) == left)
                if m.any():
                    hits[f] = px[np.nonzero(m)[0][0]]
        if not hits:
            continue
        fs = sorted(hits)
        for a_, b_ in zip(fs, fs[1:] + [None]):
            t.loc[a_, ["x", "y", "status"]] = [hits[a_][0], hits[a_][1], "detected"]
            if b_ is not None:
                for f in range(a_ + 1, b_):
                    if f in t.index:
                        w = (f - a_) / (b_ - a_)
                        p = hits[a_] + w * (hits[b_] - hits[a_])
                        t.loc[f, ["x", "y", "status"]] = [p[0], p[1], "predicted"]
    return t.reset_index()


def far_touchline(field_model, min_ratio: float = 1.5) -> Optional[str]:
    """
    Kameraya uzak yan çizgi ("y0" / "yW"): orada 1 m daha az piksel tutar (perspektif).
    İki çizgideki metre başına piksel oranı min_ratio'dan küçükse (tepeden bakış) None:
    havadaki top kuralı uygulanmaz.
    """
    L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
    ppm = []
    for y in (0.0, W):
        a, b = field_model.to_image(np.array([[L / 2 - 0.5, y], [L / 2 + 0.5, y]]))
        ppm.append(np.linalg.norm(a - b))
    if max(ppm) / max(min(ppm), 1e-6) < min_ratio:
        return None
    return "y0" if ppm[0] < ppm[1] else "yW"


def events_from_track(track: pd.DataFrame, field_model, fps: float,
                      player_tracks: Optional[pd.DataFrame] = None,
                      min_out_sec: Optional[float] = None,
                      airborne: Optional[np.ndarray] = None,
                      candidates: Optional[dict] = None,
                      statuses: Optional[tuple] = None) -> pd.DataFrame:
    """
    Top takibinden olaylar. Sadece güvenilir durumlar (görüldü / tahmin / oyuncuda)
    kullanılır; "belirsiz" ve "kayıp" kareler bilinmiyor sayılır.
    player_tracks verilirse son dokunan takım ve kaleyi savunan takım bulunur.
    airborne (kare başına bool) verilirse havadaki top kareleri de bilinmiyor sayılır.
    """
    t = track.sort_values("frame")
    ok = t.status.isin(list(statuses or config.EVENT_TRACK_STATUSES)).to_numpy() & t.x.notna().to_numpy()
    if airborne is not None:
        ok &= ~airborne
    fx = np.full(len(t), np.nan)
    fy = np.full(len(t), np.nan)
    if ok.any():
        F = field_model.to_field(ball_ground_points(t.loc[ok, ["x", "y"]].to_numpy(), field_model))
        fx[ok], fy[ok] = F[:, 0], F[:, 1]

    last_touch = defend = None
    if player_tracks is not None and len(player_tracks):
        last_touch, defend = _touch_helpers(t, fx, fy, player_tracks, fps)
    # Görüntüde UZAK yan çizginin üstündeki nokta zemin düzleminde değildir (havadaki top ya da
    # arka plandaki ağaç / kişi): homografi orada anlamsız konum verir, ör. (106, 188) m. Bilinmiyor say.
    fl = far_touchline(field_model)
    if fl is not None and ok.any():
        yline = 0.0 if fl == "y0" else config.FIELD_WIDTH_M
        xs = np.linspace(-10, config.FIELD_LENGTH_M + 10, 60)
        edge = field_model.to_image(np.c_[xs, np.full_like(xs, yline)])
        order = np.argsort(edge[:, 0])
        y_edge = np.interp(t.x.to_numpy(), edge[order, 0], edge[order, 1])
        above = ok & (t.y.to_numpy() < y_edge - config.EVENT_ABOVE_FAR_LINE_PX)
        fx[above], fy[above] = np.nan, np.nan
    else:
        above = None
    Wimg, Himg = field_model.image_size
    b = config.EVENT_BORDER_PX
    x, y = t.x.to_numpy(), t.y.to_numpy()
    at_border = np.nan_to_num((x < b) | (x > Wimg - b) | (y < b) | (y > Himg - b), nan=0).astype(bool) if b > 0 else None
    occ = net_occupancy(candidates, field_model) if candidates else None
    ev = detect_events(t.frame.to_numpy(), fx, fy, fps, last_touch, defend,
                       min_out_sec=config.EVENT_MIN_OUT_SEC if min_out_sec is None else min_out_sec,
                       at_border=at_border, far_line=far_touchline(field_model), above_far=above)
    if occ is not None and (ev.event == GOAL).any():
        ev = refine_goal_times(ev, occ, fps)
    return drop_before_goal(ev, fps)


def drop_before_goal(ev: pd.DataFrame, fps: float, restart_sec: float = config.EVENT_RESTART_SEC) -> pd.DataFrame:
    """
    Golden hemen önceki (restart_sec içinde) oyun dışı olay imkânsızdır: taç / korner / aut
    sonrası oyun yeniden başlamadan gol olamaz. Böyle bir olay takip karışıklığıdır (yan açı
    gol klibi: golden 0.6 sn önce, kaleden 18 m uzakta sahte taç).
    """
    if ev.empty or not (ev.event == GOAL).any():
        return ev
    goals = ev.frame[ev.event == GOAL].to_numpy()
    bad = [i for i, r in ev.iterrows() if r.event != GOAL
           and ((goals - r.frame > 0) & (goals - r.frame <= restart_sec * fps)).any()]
    return ev.drop(bad).reset_index(drop=True)
    return ev


def _touch_helpers(t: pd.DataFrame, fx, fy, player_tracks: pd.DataFrame, fps: float):
    """Son dokunan takım: top çıkmadan önceki son 1.5 sn'de topa en yakın gelen oyuncunun takımı."""
    from src.detection.player_detector import TEAM_OTHER

    pt = player_tracks[player_tracks.team != TEAM_OTHER]
    by_frame = {f: g for f, g in pt.groupby("frame")}
    pos = {int(f): (x, y) for f, x, y in zip(t.frame, fx, fy)}
    look = int(config.EVENT_LAST_TOUCH_SEC * fps)

    def last_touch(frame: int):
        best = (np.inf, None)
        for f in range(frame, frame - look, -1):
            g = by_frame.get(f)
            b = pos.get(f)
            if g is None or b is None or np.isnan(b[0]):
                continue
            d = np.hypot(g.field_x - b[0], g.field_y - b[1]).to_numpy()
            k = int(np.argmin(d))
            if d[k] < best[0]:
                best = (d[k], int(g.team.iloc[k]))
        return best[1] if best[0] <= config.EVENT_TOUCH_DIST_M else None

    med = pt.groupby("team").field_x.median()

    def defending(goal_x: float):
        return int((med - goal_x).abs().idxmin()) if len(med) >= 2 else None

    return last_touch, defending
