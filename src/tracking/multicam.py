"""
Çoklu kamera: aynı anı çeken iki kameranın KARARLARINI birleştirme.

SoccerTrack'te aynı maç iki kamerayla çekildi (yan açı + drone) ve kare kare eşlenebiliyor
(drone kare n = yan açı kare n; farklı klipler arası kayma = klip başlangıçlarının farkı).
Yan kamerada top takibi ~%66, drone'da ~%95; olay kararları drone'da kusursuz.

Birleştirme KARAR düzeyinde yapılır (piksel düzeyinde değil):
  - olaylar (gol / taç / korner): drone'un olayları, yan açının kare numarasına çevrilir
  - topun SAHA konumu (mini harita, highlight sinyalleri): drone'dan (tepeden, yükseklikten etkilenmez)
  - yan açının kendi görüntüsündeki top işareti: yan kameranın kendi takibi
Neden piksel düzeyinde değil (ölçüldü, günlükte): drone topun YERDEKİ noktasını verir; yan kamera
havadaki topu görür. İki kalibrasyon arasındaki fark GT ile düzeltilse bile drone'dan yan açı
görüntüsüne taşınan top medyan 51 px, %25'i 200 px'ten fazla uzakta kaldı (top isabeti %66 -> %15).
Oyuncular yerde olduğu için iki kamerada uyumlu (medyan 1.2 m).

Diğer kamera yoksa (ör. tek kameralı yeni videolar) hiçbir şey değişmez.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config

_CACHE: dict = {}
GOOD = ("detected", "predicted", "held")


def find_partner(source):
    """
    Aynı anı çeken, referans olarak kullanılabilen diğer kamera (config.TEST_VIDEOS /
    GOAL_VIDEOS çiftlerinden). Dönüş: (kaynak, kayma) ; diğer_kare = kare + kayma. Yoksa None.
    """
    if not source.camera.get("MULTICAM_USE_PARTNER"):
        return None
    from src.evaluation.eval_events import global_start
    from src.preprocessing.video_source import VideoSource

    me = Path(source.video).resolve()
    for vids in (config.TEST_VIDEOS, config.GOAL_VIDEOS):
        mine = [c for c, v in vids.items() if Path(v).resolve() == me]
        if not mine:
            continue
        for other, v in vids.items():
            if other == mine[0]:
                continue
            psrc = VideoSource(v)
            if not psrc.camera.get("MULTICAM_REFERENCE"):
                continue
            base = global_start(source.video, mine[0]) - global_start(v, other)
            key = ("shift", str(me))
            if key not in _CACHE:
                _CACHE[key] = base + refine_shift(source, psrc, base)
            return psrc, _CACHE[key]
    return None


SHIFT_SEARCH = 75          # kare: dosya adlarından hesaplanan kaymanın çevresinde aranacak düzeltme


def estimate_shift(dst_tracks: pd.DataFrame, src_tracks: pd.DataFrame, base: int, search: int = SHIFT_SEARCH,
                   sample: int = 25) -> int:
    """
    İki kameranın SİSTEM oyuncu izlerini en iyi örtüştüren kare düzeltmesi d (diğer_kare = kare + base + d):
    örnek karelerde saha konumları Macar algoritmasıyla eşlenir, eşleşme mesafelerinin ortancası en küçük
    olan d seçilir (önce 3'er kare, sonra ±2 kare ince). Etiket kullanılmaz.
    """
    from scipy.optimize import linear_sum_assignment

    a = dict(tuple(dst_tracks[dst_tracks.field_x.notna()].groupby("frame")))
    b = dict(tuple(src_tracks[src_tracks.field_x.notna()].groupby("frame")))
    frames = sorted(a)[::sample]

    def cost(d):
        ds = []
        for f in frames:
            A, B = a[f], b.get(f + base + d)
            if B is None or len(A) < 5 or len(B) < 5:
                continue
            D = np.hypot(A.field_x.to_numpy()[:, None] - B.field_x.to_numpy()[None, :],
                         A.field_y.to_numpy()[:, None] - B.field_y.to_numpy()[None, :])
            r, c = linear_sum_assignment(D)
            ds.append(np.median(D[r, c]))
        return np.mean(ds) if len(ds) >= 5 else np.inf

    coarse = min(range(-search, search + 1, 3), key=cost)
    return int(min(range(coarse - 2, coarse + 3), key=cost))


def refine_shift(source, psrc, base: int, log=print) -> int:
    """
    Dosya adlarından hesaplanan kaymanın düzeltmesi. Gerekli: iki kameranın saatleri maç boyunca kayıyor
    (etiketlerle ölçüldü: maç başında 0, 15. dk ~20 kare, 30. dk ~44 kare = 1.8 sn; drone ~%0.1 fazla
    kare kaydediyor). Düzeltilmezse yan açıda drone'dan gelen top / olay / numara 1-2 sn kayık kalıyordu.
    """
    from src.detection.player_detector import detect_video_players
    from src.tracking.player_tracker import track_players

    mine = track_players(detect_video_players(source, progress=False), source.field_model(), source.fps, source.camera)
    other = single_camera(psrc, log)["tracks"]
    d = estimate_shift(mine, other, base)
    log(f"Çift kamera: zaman hizalama düzeltmesi {d:+d} kare ({d / source.fps:+.2f} sn)")
    return d


def single_camera(source, log=print) -> dict:
    """
    Bir kameranın KENDİ analizi (önbellekli): oyuncu izleri, top izi (olaylar + gol anında ağdaki
    topa yapıştırma dahil), olaylar.
    """
    from src.detection.player_detector import detect_video_players
    from src.events.boundary_detector import airborne_frames, events_from_track, snap_ball_to_net
    from src.tracking.ball_tracker import ball_candidates_for, track_ball
    from src.tracking.player_tracker import track_players

    key = str(Path(source.video).resolve())
    if key in _CACHE:
        return _CACHE[key]
    model, fps = source.field_model(), source.fps
    tracks = track_players(detect_video_players(source), model, fps, source.camera)
    ball = track_ball(source, tracks)
    cands = ball_candidates_for(source)
    air = airborne_frames(ball, cands, model, config.EVENT_AIRBORNE_RATIO) \
        if source.camera.get("EVENT_USE_AIRBORNE") else None
    events = events_from_track(ball, model, fps, tracks, min_out_sec=source.camera.get("EVENT_MIN_OUT_SEC"),
                               airborne=air, candidates=cands, statuses=source.camera.get("EVENT_TRACK_STATUSES"))
    ball = snap_ball_to_net(ball, cands, model, events, fps)
    _CACHE[key] = {"tracks": tracks, "ball": ball, "events": events}
    return _CACHE[key]


def partner_events(source, n_frames: int, log=print) -> pd.DataFrame | None:
    """Referans kameranın olayları, BU kameranın kare numarası / saniyesiyle. Yoksa None."""
    partner = find_partner(source)
    if partner is None:
        return None
    psrc, shift = partner
    log(f"Çift kamera: olaylar {psrc.camera.name} kamerasından alınıyor (ilk seferde hazırlanır)...")
    ev = single_camera(psrc, log)["events"].copy()
    ev["frame"] = ev.frame - shift
    ev = ev[(ev.frame >= 0) & (ev.frame < n_frames)].copy()
    ev["t_sec"] = ev.frame / source.fps
    ev["detail"] = (ev.detail.astype(str) + f" [{psrc.camera.name}]").str.strip()
    return ev.reset_index(drop=True)


def partner_ball_field(source, n_frames: int | None = None, log=print) -> pd.DataFrame | None:
    """
    Referans kameranın topu, SAHA koordinatında (metre), bu kameranın kare numarasıyla:
    frame, fx, fy, status. Mini harita ve highlight sinyalleri için. Yoksa None.
    """
    partner = find_partner(source)
    if partner is None:
        return None
    psrc, shift = partner
    b = single_camera(psrc, log)["ball"]
    b = b[b.status.isin(GOOD) & b.x.notna()]
    F = psrc.field_model().to_field(b[["x", "y"]].to_numpy(float))
    out = pd.DataFrame({"frame": b.frame.to_numpy() - shift, "fx": F[:, 0], "fy": F[:, 1],
                        "status": b.status.to_numpy()})
    n = n_frames if n_frames is not None else source.info.frame_count
    return out[(out.frame >= 0) & (out.frame < n)].reset_index(drop=True)


def map_ids(src_tracks: pd.DataFrame, dst_tracks: pd.DataFrame, max_dist_m: float = 6.0,
            step: int = 5, min_share: float = 0.3) -> tuple[dict, dict]:
    """
    Diğer kameranın oyuncu izlerini (bu kameranın kare numarasına çevrilmiş) BU kameranın izleriyle
    eşler: seçilen karelerde saha konumları Macar algoritmasıyla eşleşir (<= max_dist_m), her kaynak
    iz en çok eşleştiği hedef ize bağlanır (eşleştiği karelerin >= min_share'i). Oyuncular yerde olduğu
    için iki kameranın saha konumları uyumludur (medyan 1.2 m; yan açının orta / uzak bölgesinde 3-5 m:
    sınır 4 m iken yan açı izlerinin %70'i, 6 m iken %92'si eşleniyordu).
    Dönüş: (iz eşlemesi {kaynak: hedef}, takım eşlemesi {kaynak takım: hedef takım},
            ters eşleme {hedef: kaynak} — her HEDEF izi en çok eşleştiği kaynağa; hedef kamerada izler
            sık kopuyorsa (yan açı) bir kaynak oyuncu birkaç hedef parçasına bölünür ve ters yön daha sağlamdır)
    """
    from scipy.optimize import linear_sum_assignment

    a = src_tracks[src_tracks.field_x.notna()]
    b = dst_tracks[dst_tracks.field_x.notna()]
    frames = sorted(set(a.frame.unique()) & set(b.frame.unique()))[::step]
    ga, gb = dict(tuple(a.groupby("frame"))), dict(tuple(b.groupby("frame")))
    votes: dict = {}
    team_votes: dict = {}
    seen: dict = {}
    for f in frames:
        A, B = ga[f], gb[f]
        D = np.hypot(A.field_x.to_numpy()[:, None] - B.field_x.to_numpy()[None, :],
                     A.field_y.to_numpy()[:, None] - B.field_y.to_numpy()[None, :])
        r, c = linear_sum_assignment(np.where(D <= max_dist_m, D, 1e6))
        for pid in A.player_id:
            seen[int(pid)] = seen.get(int(pid), 0) + 1
        for i, j in zip(r, c):
            if D[i, j] > max_dist_m:
                continue
            key = (int(A.player_id.iloc[i]), int(B.player_id.iloc[j]))
            votes[key] = votes.get(key, 0) + 1
            tk = (int(A.team.iloc[i]), int(B.team.iloc[j]))
            team_votes[tk] = team_votes.get(tk, 0) + 1
    best: dict = {}
    for (s, d), n in votes.items():
        if n > best.get(s, (None, 0))[1]:
            best[s] = (d, n)
    ids = {s: d for s, (d, n) in best.items() if n >= min_share * seen.get(s, 1)}
    seen_d: dict = {}
    for f in frames:
        for pid in gb[f].player_id:
            seen_d[int(pid)] = seen_d.get(int(pid), 0) + 1
    best_d: dict = {}
    for (s, d), n in votes.items():
        if n > best_d.get(d, (None, 0))[1]:
            best_d[d] = (s, n)
    rev = {d: s for d, (s, n) in best_d.items() if n >= min_share * seen_d.get(d, 1)}
    teams: dict = {}
    for (s, d), n in sorted(team_votes.items(), key=lambda kv: -kv[1]):
        if s in (0, 1) and d in (0, 1) and s not in teams and d not in teams.values():
            teams[s] = d
    return ids, teams, rev


def partner_possession(source, tracks: pd.DataFrame, n_frames: int, log=print):
    """
    Topa sahip olma, paslar ve şutlar REFERANS kameradan (drone: tepeden, oyuncu ve top konumu
    doğru), bu kameranın kare numaralarına ve OYUNCU NUMARALARINA çevrilmiş olarak. tracks: bu
    kameranın oyuncu izleri (numara ve takım eşlemesi için). Yoksa None.
    Dönüş: dict(own, passes, shots, tracks) — tracks: referans izleri (bu kameranın numaraları ve
    takımlarıyla; saha konumları referanstan)
    """
    from src.analytics.possession import defending_goals, frame_teams, ownership, passes, shots

    partner = find_partner(source)
    if partner is None:
        return None
    psrc, shift = partner
    ref = single_camera(psrc, log)
    pt = frame_teams(ref["tracks"], psrc.fps)
    b = ref["ball"]
    b = b[b.status.isin(GOOD) & b.x.notna()]
    F = psrc.field_model().to_field(b[["x", "y"]].to_numpy(float))
    ball = pd.DataFrame({"frame": b.frame.to_numpy(), "fx": F[:, 0], "fy": F[:, 1], "status": b.status.to_numpy()})
    own = ownership(pt, ball, psrc.fps)
    ps = passes(own, pt, psrc.fps)
    sh = shots(own, psrc.fps, defending_goals(pt))
    # kare numaraları -> bu kamera
    pt = pt.assign(frame=pt.frame - shift)
    for d in (own, ps, sh):
        d["frame"] = d.frame - shift
        if "t_sec" in d:
            d["t_sec"] = d.frame / source.fps
    keep = lambda d: d[(d.frame >= 0) & (d.frame < n_frames)].reset_index(drop=True)
    own, ps, sh, pt = keep(own), keep(ps), keep(sh), keep(pt)
    # Oyuncu numaraları: REFERANS kameranınki (kimlik takibi orada daha kararlı: drone IDF1 ~.88, yan ~.78).
    # Bu kameranın her izi, sahada en çok çakıştığı referans oyuncusuna bağlanır (display_ids): demoda
    # oyuncuların üstünde bu numara yazılır, böylece video, pas haritası ve sahiplik aynı numaraları kullanır.
    # Takım numaraları (renkler) bu kameranınki.
    _, teams, display_ids = map_ids(pt, tracks)
    ref_team = pt.team.to_numpy().copy()                   # referans takımları (satır eşleme cezası için)
    tmap = lambda t: teams.get(int(t), int(t))
    own["team"] = [tmap(t) if t >= 0 else -1 for t in own.team]
    own["touch_team"] = [tmap(t) if t >= 0 else -1 for t in own.touch_team]
    ps["team"] = [tmap(t) for t in ps.team]
    sh["team"] = [tmap(t) for t in sh.team]
    pt["team"] = [tmap(t) if t in (0, 1) else t for t in pt.team]
    show = map_rows(tracks, pt.assign(team=ref_team), teams)
    mapped = show.notna().mean()
    log(f"Çift kamera: sahiplik / pas / şut {psrc.camera.name} kamerasından; oyuncu numaraları "
        f"{psrc.camera.name} numaraları (bu kameranın satırlarının %{100 * mapped:.0f}'i eşlendi)")
    rows = pd.DataFrame({"frame": tracks.frame, "player_id": tracks.player_id, "show_id": show})
    return {"own": own, "passes": ps, "shots": sh, "tracks": pt, "display_ids": display_ids, "display_rows": rows}


def map_rows(dst_tracks: pd.DataFrame, src_tracks: pd.DataFrame, teams: dict, max_dist_m: float = 6.0,
             team_cost_m: float = 3.0, smooth_frames: int = 12) -> pd.Series:
    """
    KARE DÜZEYİNDE numara aktarımı: bu kameranın (dst) her satırı, aynı karede sahada en yakın REFERANS
    (src) oyuncusuna bağlanır (Macar; farklı takıma +team_cost_m ceza). Sonra her dst izinde ±smooth_frames
    çoğunluk (tek karelik karışmalar düzelsin). İz başına TEK numara (map_ids) yetmiyordu: yan açıda bir
    iz ömrü boyunca birkaç oyuncuya kayabildiği için yazılan numaraların yalnız ~%67'si doğruydu.
    teams: src takım -> dst takım. Dönüş: dst satırlarıyla hizalı numara (eşlenemeyen: NaN).
    """
    from scipy.optimize import linear_sum_assignment

    a = src_tracks[src_tracks.field_x.notna()]
    ga = dict(tuple(a.groupby("frame")))
    out = pd.Series(np.nan, index=dst_tracks.index)
    for f, B in dst_tracks[dst_tracks.field_x.notna()].groupby("frame"):
        A = ga.get(f)
        if A is None or not len(A):
            continue
        D = np.hypot(B.field_x.to_numpy()[:, None] - A.field_x.to_numpy()[None, :],
                     B.field_y.to_numpy()[:, None] - A.field_y.to_numpy()[None, :])
        at = np.array([teams.get(int(t), -9) for t in A.team])
        bt = B.team.to_numpy()
        clash = (bt[:, None] != at[None, :]) & (bt[:, None] >= 0) & (at[None, :] >= 0) & (bt[:, None] < 2) & (at[None, :] < 2)
        C = D + team_cost_m * clash
        r, c = linear_sum_assignment(np.where(D <= max_dist_m, C, 1e6))
        for i, j in zip(r, c):
            if D[i, j] <= max_dist_m:
                out[B.index[i]] = int(A.player_id.iloc[j])
    # iz içinde kayan çoğunluk
    res = out.copy()
    for pid, g in dst_tracks.assign(_m=out).sort_values("frame").groupby("player_id"):
        v = g._m.to_numpy()
        idx = g.index.to_numpy()
        for k in range(len(v)):
            w = v[max(0, k - smooth_frames):k + smooth_frames + 1]
            w = w[~np.isnan(w)]
            if len(w):
                vals, cnt = np.unique(w, return_counts=True)
                res[idx[k]] = vals[np.argmax(cnt)]
    # Aynı karede bir numara yalnız bir oyuncuda: yumuşatma iki ize aynı numarayı verdiyse, o karenin
    # bire-bir (Macar) eşlemesine dönülür; o da çakışıyorsa numara yazılmaz.
    fr = dst_tracks.frame
    dup = res.notna() & res.groupby(fr).transform(lambda v: v.duplicated(keep=False))
    res[dup] = out[dup]
    dup = res.notna() & res.groupby(fr).transform(lambda v: v.duplicated(keep=False))
    res[dup] = np.nan
    return res
