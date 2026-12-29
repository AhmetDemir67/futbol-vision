"""
Oyuncu takibi (Adım 7): her oyuncuya kimlik (ID) atayıp video boyunca izleme.

Yöntem ("tracking-by-detection"):
  1. Her iz için sabit hızlı Kalman filtresi (cv2.KalmanFilter), GÖRÜNTÜ
     pikselinde: [x, y, vx, vy]. Metre yerine piksel kullanılır; yan açıda uzak
     kenarda 1 px ~ 1 m olduğundan metre koordinatı titrer. Metreye takipten
     sonra (yumuşatılmış konumdan) çevrilir.
  2. Her karede izlerin tahmini ile tespitler Macar algoritmasıyla
     (scipy linear_sum_assignment) eşleştirilir. Maliyet:
         mesafe / oyuncu boyu  (+ takım uyuşmazlığı cezası)
     Mesafe oyuncu boyuna bölünür: uzakta 30 px, yakında 70 px boyundaki
     oyuncular için aynı eşik kullanılabilsin (perspektif).
  3. İz yaşam döngüsü:
       - Yeni iz "aday"dır, MIN_HITS kez eşleşince onaylanır (gürültü izleri elenir)
       - Eşleşmeyen iz MAX_MISSES kare boyunca Kalman tahminiyle devam eder,
         sonra silinir. Aynı oyuncu sonra görünürse YENİ ID alır (doküman 5.5)
  4. Takım: izin eşleştiği tespitlerin takım etiketlerinin çoğunluğu.

Bilinen sınırlama: oyuncular üst üste bindiğinde (occlusion) ID'ler karışabilir.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import config
from src.detection.player_detector import TEAM_OTHER

DETECTED, PREDICTED = "detected", "predicted"


@dataclass
class _Track:
    tid: int
    kf: cv2.KalmanFilter
    h: float                           # son kutu yüksekliği (px) — ölçek
    w: float
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    team_votes: dict = field(default_factory=dict)
    rows: list = field(default_factory=list)       # (frame, x, y, left, top, w, h, det_team, status)

    @property
    def team(self) -> int:
        votes = {t: n for t, n in self.team_votes.items() if t != TEAM_OTHER}
        if not votes:
            return TEAM_OTHER
        best = max(votes, key=votes.get)
        # Kaleci/hakem: oyların çoğu "diğer" ise öyle kalsın
        return best if votes[best] >= self.team_votes.get(TEAM_OTHER, 0) else TEAM_OTHER


def _make_kf(x: float, y: float, scale: float) -> cv2.KalmanFilter:
    x, y, scale = float(x), float(y), float(scale)   # numpy float64 -> matrisler float32 kalsın
    kf = cv2.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    q = (config.PLAYER_KF_PROCESS_NOISE * scale) ** 2       # ivme belirsizliği oyuncu boyuyla ölçeklenir
    kf.processNoiseCov = np.array([[0.25, 0, 0.5, 0], [0, 0.25, 0, 0.5],
                                   [0.5, 0, 1, 0], [0, 0.5, 0, 1]], np.float32) * q
    r = (config.PLAYER_KF_MEASUREMENT_NOISE * scale) ** 2
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * r
    kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
    kf.errorCovPost = np.diag([r, r, (0.1 * scale) ** 2, (0.1 * scale) ** 2]).astype(np.float32)
    return kf


class PlayerTracker:
    def __init__(self):
        self.tracks: list[_Track] = []
        self.finished: list[_Track] = []
        self._next_id = 1

    def update(self, frame: int, det: pd.DataFrame) -> None:
        """det: bu karenin tespitleri (x, y, left, top, w, h, team)."""
        preds = np.array([t.kf.predict()[:2, 0] for t in self.tracks]).reshape(-1, 2)
        D = det[["x", "y"]].to_numpy()
        assigned_t, assigned_d = set(), set()

        if len(self.tracks) and len(D):
            scale = np.array([t.h for t in self.tracks])[:, None]
            cost = np.linalg.norm(preds[:, None, :] - D[None, :, :], axis=2) / scale
            # Kayıp süresi uzadıkça belirsizlik artar -> kapı genişler
            gate = config.PLAYER_GATE + config.PLAYER_GATE_GROWTH * np.array([t.misses for t in self.tracks])[:, None]
            tt = np.array([t.team for t in self.tracks])[:, None]
            dt = det.team.to_numpy()[None, :]
            clash = (tt != dt) & (tt != TEAM_OTHER) & (dt != TEAM_OTHER)
            cost = cost + config.PLAYER_TEAM_MISMATCH_COST * clash
            big = 1e6
            r, c = linear_sum_assignment(np.where(cost <= gate, cost, big))
            for i, j in zip(r, c):
                if cost[i, j] <= gate[i, 0]:
                    self._assign(self.tracks[i], frame, det.iloc[j])
                    assigned_t.add(i)
                    assigned_d.add(j)

        # Eşleşmeyen izler: tahminle devam veya sil
        alive = []
        for i, t in enumerate(self.tracks):
            if i not in assigned_t:
                t.misses += 1
                x, y = t.kf.statePost[:2, 0]      # predict() sonrası statePost = tahmin
                t.rows.append((frame, float(x), float(y), x - t.w / 2, y - t.h, t.w, t.h, -1, PREDICTED))
            max_miss = config.PLAYER_MAX_MISSES if t.confirmed else config.PLAYER_TENTATIVE_MAX_MISSES
            (alive if t.misses <= max_miss else self.finished).append(t)
        self.tracks = alive

        # Eşleşmeyen tespitler: yeni aday iz
        for j in range(len(det)):
            if j not in assigned_d:
                d = det.iloc[j]
                t = _Track(self._next_id, _make_kf(d.x, d.y, d.h), float(d.h), float(d.w))
                self._next_id += 1
                t.team_votes[int(d.team)] = 1
                t.rows.append((frame, float(d.x), float(d.y), d.left, d.top, d.w, d.h, int(d.team), DETECTED))
                self.tracks.append(t)

    def _assign(self, t: _Track, frame: int, d) -> None:
        t.kf.correct(np.array([[d.x], [d.y]], np.float32))
        t.h, t.w = 0.8 * t.h + 0.2 * float(d.h), 0.8 * t.w + 0.2 * float(d.w)
        t.hits += 1
        t.misses = 0
        t.confirmed = t.confirmed or t.hits >= config.PLAYER_MIN_HITS
        t.team_votes[int(d.team)] = t.team_votes.get(int(d.team), 0) + 1
        x, y = t.kf.statePost[:2, 0]
        t.rows.append((frame, float(x), float(y), d.left, d.top, d.w, d.h, int(d.team), DETECTED))

    def result(self) -> pd.DataFrame:
        """Onaylanmış izlerin tüm kareleri (sondaki tahmin kareleri kırpılır)."""
        out = []
        for t in self.finished + self.tracks:
            if not t.confirmed:
                continue
            rows = t.rows
            while rows and rows[-1][-1] == PREDICTED:      # silinmeden önceki boş tahminler
                rows = rows[:-1]
            team = t.team
            out += [(f, t.tid, x, y, l, tp, w, h, s, team, dt) for f, x, y, l, tp, w, h, dt, s in rows]
        return pd.DataFrame(out, columns=["frame", "player_id", "x", "y", "left", "top", "w", "h",
                                          "status", "team", "det_team"]).sort_values(["frame", "player_id"]).reset_index(drop=True)


def _ends(t: pd.DataFrame, fps: float, xcol: str, ycol: str):
    """
    Her izin bitiş ve başlangıç durumu: konum ve hız, son / ilk ~1 sn'lik GÖRÜLEN (detected)
    karelere doğru uydurularak (tek karenin titremesi yerine). Dönüş: iki DataFrame (player_id indeksli)
    sütunlar: frame, x, y, vx, vy (birim / sn), team, h.
    """
    win = max(3, int(config.PLAYER_STITCH_FIT_SEC * fps))
    seen = t[t.status == DETECTED]
    if not len(seen):
        seen = t
    out = {}
    for side, part in (("end", seen.groupby("player_id").tail(win)), ("start", seen.groupby("player_id").head(win))):
        rows = {}
        for pid, g in part.groupby("player_id"):
            f = g.frame.to_numpy(float)
            x, y = g[xcol].to_numpy(float), g[ycol].to_numpy(float)
            f0 = f[-1] if side == "end" else f[0]
            if len(g) >= 3 and f.max() > f.min():
                px, py = np.polyfit(f - f0, x, 1), np.polyfit(f - f0, y, 1)
                rows[pid] = (px[1], py[1], px[0] * fps, py[0] * fps)
            else:
                rows[pid] = (x[-1] if side == "end" else x[0], y[-1] if side == "end" else y[0], 0.0, 0.0)
        out[side] = pd.DataFrame.from_dict(rows, orient="index", columns=["x", "y", "vx", "vy"])
    g = t.groupby("player_id")
    end = out["end"].join(g.frame.max().rename("frame")).join(g.team.first()).join(g.h.mean())
    start = out["start"].join(g.frame.min().rename("frame")).join(g.team.first()).join(g.h.mean())
    return end, start


def stitch_tracklets(tracks: pd.DataFrame, fps: float,
                     max_gap_sec: float = None, max_speed_heights: float = None,
                     field_model=None) -> pd.DataFrame:
    """
    İz birleştirme (çevrimdışı): oyuncu birinin arkasında kalınca veya tespit edilemeyince
    izi kopar ve tekrar görününce yeni ID alır. Biten izler ile sonradan başlayan izler
    arasında Macar algoritmasıyla bire-bir eşleme yapılır; eşleşenler tek ID olur, zincirler
    (A -> B -> C) tekrarlanan turlarla oluşur. Koşullar:
      - AYNI TAKIM, başlangıç bitişten sonra ve en fazla max_gap_sec içinde
      - HAREKET TAHMİNİ: izin son ~1 sn'deki hızıyla (en fazla PLAYER_STITCH_EXTRAP_SEC kadar)
        ilerletilen konumu ile yeni izin başlangıcı arasındaki mesafe, kayıp süresinde
        koşulabilecek mesafeden küçük olmalı: d <= taban + hız * süre
      - field_model verilirse hesap SAHA METRESİYLE yapılır (perspektiften bağımsız);
        verilmezse görüntüde oyuncu boyu biriminde (eski davranış).
    Maliyet = d / izin verilen yarıçap (+ süre cezası): yakın ve kısa boşluk tercih edilir.
    """
    max_gap_sec = config.PLAYER_STITCH_MAX_GAP_SEC if max_gap_sec is None else max_gap_sec
    max_speed_heights = config.PLAYER_STITCH_SPEED if max_speed_heights is None else max_speed_heights
    t = tracks.copy()
    if field_model is not None:
        F = field_model.to_field(t[["x", "y"]].to_numpy(float))
        t["_sx"], t["_sy"] = F[:, 0], F[:, 1]
        base, speed = config.PLAYER_STITCH_BASE_M, config.PLAYER_STITCH_SPEED_MPS
    else:
        t["_sx"], t["_sy"] = t.x, t.y
    max_gap = int(max_gap_sec * fps)
    for _ in range(config.PLAYER_STITCH_MAX_ROUNDS):     # her tur zincire bir halka ekler
        end, start = _ends(t, fps, "_sx", "_sy")
        ends, starts = end.index.to_numpy(), start.index.to_numpy()
        if not len(ends) or not len(starts):
            break
        dtf = start.frame.to_numpy()[None, :] - end.frame.to_numpy()[:, None]      # (bitiş, başlangıç)
        dt = dtf / fps
        ext = np.clip(dt, 0, config.PLAYER_STITCH_EXTRAP_SEC)
        px = end.x.to_numpy()[:, None] + end.vx.to_numpy()[:, None] * ext
        py = end.y.to_numpy()[:, None] + end.vy.to_numpy()[:, None] * ext
        d = np.hypot(start.x.to_numpy()[None, :] - px, start.y.to_numpy()[None, :] - py)
        if field_model is not None:
            radius = base + speed * dt
        else:
            scale = 0.5 * (end.h.to_numpy()[:, None] + start.h.to_numpy()[None, :])
            d = d / scale
            radius = 1.0 + max_speed_heights * dt
        same_team = end.team.to_numpy()[:, None] == start.team.to_numpy()[None, :]
        ok = (dtf > 0) & (dtf <= max_gap) & same_team & (d <= radius)
        ok &= ends[:, None] != starts[None, :]
        if not ok.any():
            break
        cost = np.where(ok, d / np.maximum(radius, 1e-6) + config.PLAYER_STITCH_TIME_COST * dt, 1e6)
        r, c = linear_sum_assignment(cost)
        mapping = {int(starts[j]): int(ends[i]) for i, j in zip(r, c) if ok[i, j]}
        if not mapping:
            break
        t["player_id"] = t.player_id.map(lambda p: mapping.get(p, p))
    t = t.drop(columns=["_sx", "_sy"])
    return t.sort_values(["frame", "player_id"]).reset_index(drop=True)


def _vote_team(det_team: pd.Series) -> int:
    """İzin (parçanın) takımı: tespit takımlarının çoğunluğu; çoğunluk "diğer" ise diğer."""
    v = det_team[det_team >= 0].value_counts()
    if not len(v):
        return TEAM_OTHER
    teams = v.drop(TEAM_OTHER, errors="ignore")
    if not len(teams):
        return TEAM_OTHER
    best = teams.idxmax()
    return int(best) if teams[best] >= v.get(TEAM_OTHER, 0) else TEAM_OTHER


def split_at_encounters(tracks: pd.DataFrame, fps: float) -> pd.DataFrame:
    """
    Karşılaşma anlarında izleri kesme (birleştirmeden ÖNCE).

    İki oyuncu üst üste bindiğinde (yan açıda biri diğerinin arkasında) veya iz kaybolup
    tahminle sürdüğünde, takipçi kare kare en yakın tespiti seçtiği için kimlikler yer
    değiştirebilir. Bu "riskli" kareler (başka bir ize PLAYER_ENCOUNTER_DIST boydan yakın veya
    tahmin) izden ayrılır, iz parçalara bölünür. Parçaların takımı kendi tespitlerinden
    yeniden oylanır. Ardından stitch_tracklets parçaları hareket tahmini (karşılaşma öncesi
    hız ve yön) + takım ile yeniden bağlar ve fill_gaps aradaki kareleri doldurur.
    """
    t = tracks.sort_values(["player_id", "frame"]).reset_index(drop=True)
    risky = (t.status == PREDICTED).to_numpy().copy()
    # Aynı karedeki izler arası mesafe (oyuncu boyu biriminde)
    for f, g in t.groupby("frame"):
        if len(g) < 2:
            continue
        xy = g[["x", "y"]].to_numpy(float)
        h = g.h.to_numpy(float)
        d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        d = d / (0.5 * (h[:, None] + h[None, :]))
        np.fill_diagonal(d, np.inf)
        risky[g.index[(d < config.PLAYER_ENCOUNTER_DIST).any(axis=1)]] = True
    # Kısa temiz araları da riskli say (karşılaşma sırasında bir an ayrılma)
    pad = int(config.PLAYER_ENCOUNTER_MIN_CLEAN_SEC * fps)
    seg = np.zeros(len(t), int)
    next_id = int(t.player_id.max()) + 1
    keep = np.ones(len(t), bool)
    keep_risky = config.PLAYER_SPLIT_KEEP_RISKY
    for pid, g in t.groupby("player_id"):
        idx = g.index.to_numpy()
        r = risky[idx]
        if not r.any():
            seg[idx] = pid
            continue
        # aynı etiketli (temiz / riskli) koşular; kısa temiz koşular riskli sayılır
        runs, a = [], 0
        for k in range(1, len(r) + 1):
            if k == len(r) or r[k] != r[a]:
                runs.append([a, k, bool(r[a])])
                a = k
        for run in runs:
            if not run[2] and run[1] - run[0] < pad:
                run[2] = True
        merged = []                                       # komşu riskli koşuları birleştir
        for run in runs:
            if merged and merged[-1][2] and run[2]:
                merged[-1][1] = run[1]
            else:
                merged.append(run)
        first = True
        for a, b, is_risky in merged:
            if is_risky and not keep_risky:
                keep[idx[a:b]] = False                    # eski davranış: riskli kareler atılır
                continue
            seg[idx[a:b]] = pid if first else next_id
            next_id += 0 if first else 1
            first = False
    t["player_id"] = seg
    t = t[keep].copy()
    team = t.groupby("player_id").det_team.apply(_vote_team)
    t["team"] = t.player_id.map(team)
    return t.sort_values(["frame", "player_id"]).reset_index(drop=True)


def fill_gaps(tracks: pd.DataFrame, fps: float, max_gap_sec: float = None) -> pd.DataFrame:
    """Aynı ID'nin parçaları arasındaki kısa boşlukları doğrusal ara değerlemeyle doldurur (durum: tahmin)."""
    max_gap = int((config.PLAYER_FILL_MAX_GAP_SEC if max_gap_sec is None else max_gap_sec) * fps)
    cols = ["x", "y", "left", "top", "w", "h"]
    add = []
    for pid, g in tracks.groupby("player_id"):
        f = g.frame.to_numpy()
        gaps = np.nonzero((np.diff(f) > 1) & (np.diff(f) <= max_gap + 1))[0]
        for k in gaps:
            a, b = g.iloc[k], g.iloc[k + 1]
            fr = np.arange(f[k] + 1, f[k + 1])
            w = (fr - f[k]) / (f[k + 1] - f[k])
            row = {c: a[c] + (b[c] - a[c]) * w for c in cols}
            row.update(frame=fr, player_id=pid, status=PREDICTED, team=a.team, det_team=-1)
            add.append(pd.DataFrame(row))
    if not add:
        return tracks
    out = pd.concat([tracks] + add, ignore_index=True)
    return out.sort_values(["frame", "player_id"]).reset_index(drop=True)


def team_sides(tracks: pd.DataFrame) -> dict[int, float]:
    """
    Takım -> savunduğu kalenin x'i (0 veya FIELD_LENGTH_M).
    Her karede iki takımın SONDAN İKİNCİ oyuncusunun (kaleci hariç yaklaşık savunma hattı) x'i
    karşılaştırılır; sol kaleye daha yakın olan takım o karede "solu savunuyor" oyu alır.
    Oyların çoğunluğu kazanır. İlk sürüm takımların ortalama x'iydi: 30 sn'lik klipte iki takımın
    ortalaması 51 / 50 m çıkınca kaleciler ters takımlara verildi (drone 6:30, sahiplik uyumu %10).
    """
    L = config.FIELD_LENGTH_M
    t = tracks[tracks.team.isin((0, 1)) & tracks.field_x.notna()]
    if t.team.nunique() < 2:
        return {}
    second = t.groupby(["frame", "team"]).field_x.apply(lambda s: np.sort(s.to_numpy())[1] if len(s) > 1 else np.nan)
    w = second.unstack("team").dropna()
    if len(w):
        left = 0 if (w[0] < w[1]).mean() >= 0.5 else 1
    else:
        m = t.groupby("team").field_x.mean()
        left = int(m.idxmin())
    return {left: 0.0, 1 - left: L}


def assign_goalkeepers(tracks: pd.DataFrame,
                       box_depth_m: float | None = None,
                       min_frames: int = config.KEEPER_MIN_FRAMES) -> pd.DataFrame:
    """
    Kaleci ataması: kaleciler takımlarından farklı renk forma giyer, bu yüzden
    renk kümelemesi onları "diğer" (TEAM_OTHER) yapar. Bir "diğer" izi zamanının
    çoğunu bir kalenin önünde (kale çizgisine <= box_depth_m) geçiriyorsa kalecidir;
    takımı, o kaleyi savunan takımdır = saha oyuncularının ortalama x konumu o
    kaleye daha yakın olan takım. Hakemler sahanın ortasında dolaştığı için
    "diğer" olarak kalır. Sütun eklenir: is_keeper.
    """
    t = tracks.copy()
    t["is_keeper"] = False
    if "field_x" not in t.columns:
        return t
    L = config.FIELD_LENGTH_M
    # Metre eşikleri 105 x 68 sahaya göre seçildi; küçük sahada (halı saha 50 x 30) oranla küçülür (büyük sahada aynı).
    # Ölçeklenmeden kalenin önü "20 m", ortadan sapma "20 m" halı sahanın neredeyse tamamıydı.
    kx, ky = L / 105.0, config.FIELD_WIDTH_M / 68.0
    box_depth_m = (config.KEEPER_MAX_DIST_FROM_GOAL_M if box_depth_m is None else box_depth_m) * kx
    max_dy, max_med_depth = config.KEEPER_MAX_DY_M * ky, config.KEEPER_MAX_MEDIAN_DEPTH_M * kx
    teams = t[t.team != TEAM_OTHER]
    if teams.team.nunique() < 2:
        return t
    sides = team_sides(t)                                    # takım -> savunduğu kale
    goal_team = {gx: tm for tm, gx in sides.items()}
    for pid, g in t[t.team == TEAM_OTHER].groupby("player_id"):
        if len(g) < min_frames:
            continue
        near_left = (g.field_x < box_depth_m).mean()
        near_right = (g.field_x > L - box_depth_m).mean()
        if max(near_left, near_right) < 0.7:
            continue
        # kale ağzının önünde mi (köşe bayrağındaki kornerci de kale çizgisine yakındır: drone 15:30
        # klibinde 30 sn korner bekleyen oyuncu savunan takımın "kalecisi" yapılmıştı)
        if (g.field_y - config.FIELD_WIDTH_M / 2).abs().median() > max_dy:
            continue
        goal_x = 0.0 if near_left > near_right else L
        team = goal_team[goal_x]                              # bu kaleyi savunan takım
        t.loc[g.index, "team"] = team
        t.loc[g.index, "is_keeper"] = True
    # İkinci geçiş: forma rengi bir takımınkine benzeyen kaleci "diğer" olmaz, RAKİP takıma
    # atanabilir (drone 2 dk: sağ kalenin kalecisi sol kaleyi savunan takımda göründü; canlı
    # ofsayt onu rakip kale önünde bekleyen hücumcu sandı). Kalesi olmayan her kale için:
    # kareleri çoğunlukla kale önünde geçen ve o kaleye EN YAKIN oyuncu olan iz kalecidir
    # (ilk geçişte "diğer" bir iz kaleci sayılmış olsa bile: kale çevresindeki hakem / kopuk iz).
    for goal_x in (0.0, L):
        defender = goal_team[goal_x]
        depth = (t.field_x - goal_x).abs()
        deepest = depth.groupby(t.frame).transform("min") == depth   # karedeki en geride oyuncu
        # Seçim, en geride olunan KARE SAYISIYLA (oranla değil: birkaç saniyelik kopuk iz kendi
        # ömrünün %100'ünde en geride olabilir)
        best, best_n, best_frac = None, 0, 0.0
        for pid, g in t.groupby("player_id"):
            # Takımı hücumdayken kaleci 20-30 m öne çıkabilir (drone 2 dk: kalecinin yalnız %29'u
            # kaleye < 20 m, ama %92'sinde kaleye en yakın oyuncu) -> ölçüt "en geride olma"
            if len(g) < min_frames or depth[g.index].median() > max_med_depth:
                continue
            if (g.field_y - config.FIELD_WIDTH_M / 2).abs().median() > max_dy:
                continue
            n = int(deepest[g.index].sum())
            if n > best_n:
                best, best_n, best_frac = pid, n, n / len(g)
        if best is not None and best_frac >= config.KEEPER_MIN_DEEPEST_FRAC:
            idx = t.index[t.player_id == best]
            t.loc[idx, "team"] = defender
            t.loc[idx, "is_keeper"] = True
    return t


def mark_linesmen(tracks: pd.DataFrame, fps: float,
                  band_m: float = None, min_frac: float = None, min_sec: float = None) -> pd.DataFrame:
    """
    Yan hakem: ömrünün çoğunu (>= min_frac) bir kenar çizgisine band_m'den yakın geçiren uzun iz.
    Yan hakem ofsayt çizgisini takip ettiği için bir takıma atanırsa "ofsayt pozisyonunda hücumcu"
    görünür (yan 2 dk: siyah formalı yan hakem koyu takıma atanmış, "19 m ofsayt"). Takımı "diğer"
    yapılır. Kanat oyuncuları bile bu kadar sürekli çizgi üstünde durmaz.
    """
    band_m = config.LINESMAN_BAND_M if band_m is None else band_m
    min_frac = config.LINESMAN_MIN_FRAC if min_frac is None else min_frac
    min_sec = config.LINESMAN_MIN_SEC if min_sec is None else min_sec
    t = tracks.copy()
    if "field_y" not in t.columns:
        return t
    W = config.FIELD_WIDTH_M
    on_line = (t.field_y.abs() < band_m) | ((t.field_y - W).abs() < band_m)
    frac = on_line.groupby(t.player_id).mean()
    n = t.groupby("player_id").size()
    lines = frac.index[(frac >= min_frac) & (n >= min_sec * fps)]
    sel = t.player_id.isin(lines) & ~t.get("is_keeper", False)
    t.loc[sel, "team"] = TEAM_OTHER
    return t


def track_players(detections: pd.DataFrame, field_model=None, fps: float = None, camera=None) -> pd.DataFrame:
    """
    Tüm video için oyuncu takibi. detections: detect_video_players çıktısı.
    fps verilirse kopan izler birleştirilir (stitch_tracklets).
    camera verilirse kameraya özgü ayarlar kullanılır (ör. karşılaşma kesme yalnız drone'da).
    Dönüş: [frame, player_id, x, y, left, top, w, h, status, team, (field_x, field_y)]
    """
    tr = PlayerTracker()
    by_frame = dict(tuple(detections.groupby("frame")))
    empty = detections.iloc[:0]
    for f in range(int(detections.frame.max()) + 1):
        tr.update(f, by_frame.get(f, empty).reset_index(drop=True))
    res = tr.result()
    if fps and len(res):
        split = camera.get("PLAYER_SPLIT_ENCOUNTERS") if camera else config.PLAYER_SPLIT_ENCOUNTERS
        if split:
            res = split_at_encounters(res, fps)
        res = stitch_tracklets(res, fps, field_model=field_model)
        res = fill_gaps(res, fps)
    if len(res):
        # numaraları sıkıştır: ilk görünme sırasıyla 1, 2, 3, ... (kesme / birleştirme sonrası "764" gibi
        # büyük numaralar ekranda kalmasın)
        first = res.groupby("player_id").frame.min().sort_values(kind="stable")
        res["player_id"] = res.player_id.map({p: k + 1 for k, p in enumerate(first.index)})
    if field_model is not None and len(res):
        F = field_model.to_field(res[["x", "y"]].to_numpy())
        res["field_x"], res["field_y"] = F[:, 0], F[:, 1]
        res = assign_goalkeepers(res)
        if fps:
            res = mark_linesmen(res, fps)
    return res
