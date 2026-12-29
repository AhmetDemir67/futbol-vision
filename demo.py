"""
Şu ana kadar yapılan adımların görsel demosu.

    python demo.py                    # top takibi (Adım 5) — varsayılan, yan açı
    python demo.py --camera drone     # aynı anlar, drone (üst açı) kamerası
    python demo.py --mode adaylar     # ham top adayları (Adım 4)
    python demo.py --save             # ayrıca data/output/demo_<kamera>.mp4 olarak kaydet
    python demo.py --start 60 --seconds 20
    python demo.py --gizle-gercek     # yeşil gerçek konum işaretini gösterme

Pencerede:
  kırmızı çizgiler : homografi ile kareye yansıtılan saha şablonu (Adım 3)
  yeşil artı       : veri setindeki gerçek top konumu (karşılaştırma için)

  --mode takip (varsayılan):
    kutular        : oyuncular (Adım 6) — kırmızı/mavi: iki takım, gri: kaleci/hakem
    kutu üstü sayı : oyuncu numarası (Adım 7 takip ID'si); kesikli kutu = oyuncu
                     o an görünmüyor, konumu Kalman ile tahmin ediliyor
    --ids-gizle    : numaraları gösterme (sadece kutular)
    olay yazısı    : top oyun dışına çıkınca (Adım 8) birkaç saniye "TAÇ!", "GOL!",
                     "KORNER!", "AUT!" yazısı; sol altta şimdiye kadarki olaylar
    --gol          : gol içeren ikinci test klibini aç
    istatistik     : kutunun üstünde anlık hız (km/sa) ve o ana kadar koşulan mesafe
                     (Adım 9); hız sprint eşiğini aşınca yazı sarı. Sağda "en çok koşanlar".
    ısı haritası   : mini sahada takımın o ana kadar bulunduğu yerler (Adım 9)
    turuncu daire  : takip edilen top (bir adayla eşleşti)
    mor daire      : tahmin edilen konum (top görünmüyor, Kalman tahmini)
    sarı daire     : top görünmüyor ama bir oyuncuda ("OYUNCUDA"): o oyuncuyla birlikte gider
    daire yok      : "belirsiz" — iz tutarsız sıçruyor (ör. top oyuncunun elinde), gösterilmez
    iz çizgisi     : topun son 1.5 sn'deki yolu
    sağ üst        : kuşbakışı mini saha: oyuncular (takım renginde) ve top
  --mode adaylar:
    kırmızı daire  : en yüksek puanlı top adayı (Adım 4)
    sarı daireler  : diğer top adayları

Ekran düzeni:
  yan açı : üstte panoramanın tamamı, altta topun bulunduğu bölgenin yakın
            görünümü (beyaz çerçeve panoramada yakın görünümün yerini gösterir)
  drone   : tam ekran kuşbakışı görüntü, sol altta topun etrafının büyütülmüş hali

Arayüz (sade): sağ üstteki MENÜ düğmesiyle neyin görüneceği seçilir (oyuncu
numaraları, hız, mesafe, ısı haritası, diziliş, olay listesi...). Alttaki çubukta
oynat/duraklat, zaman çizelgesi (olaylar işaretli, highlight'lar turuncu; tıklayınca
o ana atlar) ve "Sonraki highlight" düğmesi var. Ayrıntı: src/ui/menu.py

VAR düğmesi (ya da v): video durur ve videonun yerinde o anın VAR incelemesi açılır (top
çizgiyi geçti mi, ofsayt çizgisi); "Kapat", v ya da Esc ile videoya dönülür. Resim
data/output/var/ altına da kaydedilir.

Tuşlar: boşluk = duraklat/devam, m = menü, n = sonraki highlight, v = VAR,
        d = sonraki kare (duraklatılmışken), q veya Esc = çık
"""
import argparse
import queue
import threading
import time

import cv2
import numpy as np
import pandas as pd

import config
from src.detection.ball_detector import BallDetector
from src.analytics.possession import pass_network
from src.ui.pass_panel import PassPanel
from scipy.ndimage import gaussian_filter
from src.evaluation.soccertrack import load_ball_gt
from src.preprocessing.field_detection import render_topview_template
from src.preprocessing.frame_utils import VideoWriter, _run_ffmpeg
from src.preprocessing.video_source import VideoSource
from src.events.goal_detector import in_goal_net
from src.tracking.ball_tracker import DETECTED, HELD, PREDICTED
from src.ui.menu import Ui

CANVAS_W, CANVAS_H = 1600, 900   # 16:9 gösterim tuvali
ZOOM_W_FULLRES = 1400            # Yakın görünümün tam çözünürlükteki genişliği (px)
ZOOM_SMOOTH = 0.15               # Yakın görünüm kamerasının yumuşatma katsayısı
ZOOM_MAX_STEP_FULLRES = 40       # Yakın görünüm kare başına en fazla bu kadar kayar (tam çöz. px)
DRONE_ZOOM_HALF_FULLRES = 200    # Drone büyüteci: tam çözünürlükte 400x400 px bölge
DRONE_INSET = 360                # Büyüteç penceresinin ekrandaki boyutu
TRAIL_MAX_JUMP_PX = 60           # iz çizgisinde kare başına bundan uzun sıçrama çizilmez
TRAIL_FRAMES = 38                # İz çizgisi uzunluğu (~1.5 sn)
MINIMAP_PX_PER_M = 3             # Kuşbakışı mini saha ölçeği
TRACK_COLORS = {DETECTED: (0, 140, 255), PREDICTED: (255, 0, 200), HELD: (0, 230, 255)}  # turuncu/mor/sarı
TEAM_COLORS = {0: (60, 60, 230), 1: (230, 160, 40), 2: (170, 170, 170)}  # kırmızı / mavi / gri (BGR)


# Görünüm ayarları: arayüz menüsünün tık kutuları (src/ui/menu.py) bu sözlüğü değiştirir
SETTINGS: dict = {}
HEAT_SIGMA_M = 2.0
BAR_H = 46                       # alt kontrol çubuğu yüksekliği
DISPLAY_STATUSES = tuple(TRACK_COLORS)   # kamera profiline göre main() içinde ayarlanır
MINIMAP_BALL: dict = {}                  # çift kamera: kare -> (saha x, saha y, durum) drone'dan
OFFSIDE: dict = {}                       # kare -> OffsideState (canlı ofsayt çizgisi)
POSS: dict = {}                          # 'own': kare başına sahip, 'passes': paslar, 'tracks': izler
DISPLAY_IDS: dict = {}                   # çift kamera: (kare, iz) -> ekranda yazılan (drone) numara
_NET_CACHE: dict = {}                    # (takım, saniye) -> pas ağı (her saniye yeniden)
OFFSIDE_LINE_COLOR = (255, 220, 0)      # camgöbeği (BGR)
OFFSIDE_COLORS = {"ofsayt": (0, 0, 255), "kil payi": (0, 220, 255)}


def on(key: str, default=False):
    return SETTINGS.get(key, default)


def _dashed_rect(img, p0, p1, color, dash=4):
    (x0, y0), (x1, y1) = p0, p1
    for x in range(x0, x1, 2 * dash):
        cv2.line(img, (x, y0), (min(x + dash, x1), y0), color, 1)
        cv2.line(img, (x, y1), (min(x + dash, x1), y1), color, 1)
    for y in range(y0, y1, 2 * dash):
        cv2.line(img, (x0, y), (x0, min(y + dash, y1)), color, 1)
        cv2.line(img, (x1, y), (x1, min(y + dash, y1)), color, 1)


def draw_players(img, players_f, s):
    """
    Oyuncu kutuları takım renginde; takip varsa kutunun üstünde oyuncu numarası.
    Tahmin edilen (o an görünmeyen) oyuncu kesikli kutuyla çizilir.
    """
    if players_f is None:
        return img
    has_id = "player_id" in players_f.columns
    placed = []                                   # yerleştirilmiş yazıların kutuları
    # Kameraya yakın (görüntüde aşağıdaki) oyuncular önce: yazıları öncelikli
    for r in players_f.sort_values("y", ascending=False).itertuples(index=False):
        c = TEAM_COLORS.get(int(r.team), TEAM_COLORS[2])
        p0 = (int(r.left * s), int(r.top * s))
        p1 = (int((r.left + r.w) * s), int((r.top + r.h) * s))
        if on("kutular", True):
            if has_id and r.status == "predicted":
                _dashed_rect(img, p0, p1, c)
            else:
                cv2.rectangle(img, p0, p1, c, 1)
        if has_id:
            pid, col = str(int(r.player_id)), (255, 255, 255)
            if DISPLAY_IDS:                       # çift kamera: o karedeki drone numarası (eşlenemeyen: "?")
                d = getattr(r, "show_id", np.nan)
                pid = str(int(d)) if np.isfinite(d) else "?"
            parts = [pid] if on("numara") else []
            v = getattr(r, "speed_kmh", np.nan)
            if on("hiz") and np.isfinite(v):
                parts.append(f"{v:.0f}km/sa")
                if v >= config.SPRINT_KMH:
                    col = (0, 255, 255)            # sprint: sarı
            d = getattr(r, "dist_m", np.nan)
            if on("mesafe") and np.isfinite(d):
                parts.append(f"{d:.0f}m")
            if parts:
                _label(img, placed, p0, p1, " ".join(parts), parts[0], col)
    return img


LABEL_FONT, LABEL_SCALE = cv2.FONT_HERSHEY_SIMPLEX, 0.4


def _label(img, placed: list, p0, p1, txt: str, short: str, col) -> None:
    """
    Çakışmasız etiket: yazı başka bir yazının üstüne binecekse önce kutunun altı
    denenir, o da doluysa sadece numara yazılır; o da sığmazsa yazılmaz.
    Yan açıda uzak kenardaki oyuncular görüntüde üst üste olduğu için gerekli.
    """
    for t in (txt, short):
        (tw, th), _ = cv2.getTextSize(t, LABEL_FONT, LABEL_SCALE, 1)
        for org in ((p0[0], p0[1] - 3), (p0[0], p1[1] + th + 3)):          # üstü, altı
            box = (org[0] - 1, org[1] - th - 2, org[0] + tw + 1, org[1] + 3)
            if all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in placed):
                placed.append(box)
                cv2.putText(img, t, org, LABEL_FONT, LABEL_SCALE, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, t, org, LABEL_FONT, LABEL_SCALE, col, 1, cv2.LINE_AA)
                return


class LiveStats:
    """
    Oynatma sırasında birikenler: takım başına ısı ızgarası (1 m hücre, kuşbakışı
    saha + kenar payı) ve oyuncu başına o ana kadarki mesafe.
    """

    def __init__(self, margin_m: float, formations=None, fps: float = 25.0):
        self.m = margin_m
        self.forms, self.fps = formations, fps
        shape = (int(config.FIELD_WIDTH_M + 2 * margin_m), int(config.FIELD_LENGTH_M + 2 * margin_m))
        self.H = {0: np.zeros(shape), 1: np.zeros(shape)}
        self.dist = {}      # iz -> (mesafe, takım)

    def add(self, players_f) -> None:
        if players_f is None or not len(players_f):
            return
        for r in players_f.itertuples(index=False):
            if np.isfinite(getattr(r, "dist_m", np.nan)):
                self.dist[int(r.player_id)] = (float(r.dist_m), int(r.team))
            if int(r.team) in self.H and np.isfinite(r.field_x):
                i, j = int(r.field_y + self.m), int(r.field_x + self.m)
                h = self.H[int(r.team)]
                if 0 <= i < h.shape[0] and 0 <= j < h.shape[1]:
                    h[i, j] += 1

    def heat_overlay(self, mm: np.ndarray, team: int) -> None:
        """Mini sahanın üstüne (yerinde) yarı saydam ısı haritası."""
        G = gaussian_filter(self.H[team], HEAT_SIGMA_M)
        if G.max() <= 0:
            return
        G = cv2.resize(G / G.max(), (mm.shape[1], mm.shape[0]), interpolation=cv2.INTER_LINEAR)
        color = cv2.applyColorMap((G * 255).astype(np.uint8), cv2.COLORMAP_JET)
        a = np.clip((G - 0.05) / 0.5, 0, 0.75)[:, :, None]
        mm[:] = (mm * (1 - a) + color * a).astype(np.uint8)

    def formation_at(self, idx: int) -> str:
        """O anın 30 sn'lik penceresindeki dizilişler (Adım 10)."""
        if self.forms is None or not len(self.forms):
            return ""
        t = idx / self.fps
        w = self.forms[(self.forms.bas_sn <= t) & (self.forms.bit_sn > t)]
        return "   ".join(f"T{r.takim}: {r.dizilis}" for r in w.sort_values("takim").itertuples())

    def leaders(self, n: int = 5):
        return sorted(((p, d, t) for p, (d, t) in self.dist.items()), key=lambda z: -z[1])[:n]


def draw_offside(img, st, model, s):
    """
    Canlı ofsayt çizgisi: savunan takımın sondan ikinci oyuncusunun (ya da topun) hizasında
    sahanın enine çizgi (homografiyle perspektife uygun) + ofsayt pozisyonundaki hücumcular.
    """
    if st is None:
        return img
    W = config.FIELD_WIDTH_M
    p = model.to_image(np.array([[st.line_x, 0.0], [st.line_x, W]])) * s
    p0, p1 = tuple(int(v) for v in p[0]), tuple(int(v) for v in p[1])
    th = 2 if img.shape[0] < 1500 else 3
    cv2.line(img, p0, p1, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.line(img, p0, p1, OFFSIDE_LINE_COLOR, th, cv2.LINE_AA)
    for r in st.players.itertuples():
        c = (int(r.x * s), int(r.y * s))
        col = OFFSIDE_COLORS[r.durum]
        cv2.circle(img, c, 10, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.circle(img, c, 10, col, 2, cv2.LINE_AA)
        _outlined(img, f"#{r.player_id} {r.pay_m:+.1f}m", (c[0] + 12, c[1] + 4), 0.45, col)
    return img


def draw_track(img, track, idx, s):
    """Takip edilen top + iz çizgisi (ölçeklenmiş kare üzerine)."""
    if not on("top", True):
        return img
    fr, X, Y, ok, st = _track_arrays(track)
    i1 = np.searchsorted(fr, idx, side="right")
    i0 = np.searchsorted(fr, idx - TRAIL_FRAMES, side="left")
    sel = np.arange(i0, i1)[ok[i0:i1]]                    # belirsiz/kayıp noktalar izde yok
    pts = np.round(np.c_[X[sel], Y[sel]] * s).astype(np.int32)
    for i in range(1, len(pts)):
        # kopuk yerlerde ve büyük sıçramalarda (iz başka nesneden topa geçti) çizgi çekme
        if fr[sel[i]] - fr[sel[i - 1]] == 1 and np.hypot(*(pts[i] - pts[i - 1])) < TRAIL_MAX_JUMP_PX:
            cv2.line(img, tuple(int(v) for v in pts[i - 1]), tuple(int(v) for v in pts[i]),
                     (0, 220, 255), 2, cv2.LINE_AA)
    if i1 and fr[i1 - 1] == idx and ok[i1 - 1]:
        c = (int(X[i1 - 1] * s), int(Y[i1 - 1] * s))
        cv2.circle(img, c, 9, TRACK_COLORS[st[i1 - 1]], 2, cv2.LINE_AA)
    return img


_TRACK_CACHE: dict = {}


def _track_arrays(track):
    """Top izinin numpy dizileri (kare, x, y, geçerli mi, durum): her karede pandas dilimlemek yavaştı."""
    key = id(track)
    if key not in _TRACK_CACHE:
        _TRACK_CACHE.clear()
        st = track.status.to_numpy()
        shown = [k for k in TRACK_COLORS if k in DISPLAY_STATUSES]
        _TRACK_CACHE[key] = (track.index.to_numpy(), track.x.to_numpy(float), track.y.to_numpy(float),
                             np.isin(st, shown), st)
    return _TRACK_CACHE[key]


MINIMAP_MARGIN_M = 3.0
_MM_TEMPLATE: dict = {}


def _minimap_template(margin: float) -> np.ndarray:
    if margin not in _MM_TEMPLATE:
        _MM_TEMPLATE[margin] = render_topview_template(MINIMAP_PX_PER_M, margin)
    return _MM_TEMPLATE[margin]


def draw_minimap(canvas, track, idx, model, top_right, players_f=None, live=None):
    """Kuşbakışı saha şablonu üzerinde oyuncuların ve topun saha konumu (+ ısı haritası)."""
    x1, y0 = top_right
    if not on("mini_saha", True):
        _side_texts(canvas, live, idx, x1, y0, 0, 330)
        return
    margin = MINIMAP_MARGIN_M
    mm = _minimap_template(margin).copy()
    heat = on("isi", 0)
    if live is not None and heat:
        live.heat_overlay(mm, heat - 1)
    if players_f is not None and len(players_f):
        F = model.to_field(players_f[["x", "y"]].to_numpy())
        for (fx, fy), team in zip(F, players_f.team.to_numpy()):
            p = (int((fx + margin) * MINIMAP_PX_PER_M), int((fy + margin) * MINIMAP_PX_PER_M))
            cv2.circle(mm, p, 3, TEAM_COLORS.get(int(team), TEAM_COLORS[2]), -1, cv2.LINE_AA)
    net_team = on("pas_agi", 0) - 1
    if net_team >= 0 and POSS:
        nodes, edges = _pass_net(net_team, idx)
        P = {int(r.player_id): (int((r.x + margin) * MINIMAP_PX_PER_M), int((r.y + margin) * MINIMAP_PX_PER_M))
             for r in nodes.itertuples()}
        col = TEAM_COLORS.get(net_team, TEAM_COLORS[2])
        for e in edges.itertuples():
            if e.a in P and e.b in P:
                cv2.line(mm, P[e.a], P[e.b], (255, 255, 255), min(6, 1 + int(e.n)), cv2.LINE_AA)
        for r in nodes.itertuples():
            if int(r.player_id) in P:
                rad = 4 + min(8, int(r.n))
                cv2.circle(mm, P[int(r.player_id)], rad, col, -1, cv2.LINE_AA)
                cv2.circle(mm, P[int(r.player_id)], rad, (0, 0, 0), 1, cv2.LINE_AA)
    if on("sut") and POSS and len(POSS["shots"]):
        for r in POSS["shots"][POSS["shots"].frame <= idx].itertuples():
            gx = config.FIELD_LENGTH_M if r.x > config.FIELD_LENGTH_M / 2 else 0.0
            p0 = (int((r.x + margin) * MINIMAP_PX_PER_M), int((r.y + margin) * MINIMAP_PX_PER_M))
            p1 = (int((gx + margin) * MINIMAP_PX_PER_M), int((r.hedef_y + margin) * MINIMAP_PX_PER_M))
            col = TEAM_COLORS.get(int(r.team), TEAM_COLORS[2])
            cv2.line(mm, p0, p1, col, 1, cv2.LINE_AA)
            cv2.circle(mm, p0, 6, col, -1 if r.isabet else 2, cv2.LINE_AA)
            cv2.circle(mm, p0, 6, (0, 0, 0), 1, cv2.LINE_AA)
    st = OFFSIDE.get(idx) if on("ofsayt") else None
    if st is not None:
        xm = int((st.line_x + margin) * MINIMAP_PX_PER_M)
        cv2.line(mm, (xm, int(margin * MINIMAP_PX_PER_M)),
                 (xm, int((config.FIELD_WIDTH_M + margin) * MINIMAP_PX_PER_M)), OFFSIDE_LINE_COLOR, 2, cv2.LINE_AA)
        if len(st.players):
            Fo = model.to_field(st.players[["x", "y"]].to_numpy(float))
            for (fx, fy), durum in zip(Fo, st.players.durum):
                p = (int((fx + margin) * MINIMAP_PX_PER_M), int((fy + margin) * MINIMAP_PX_PER_M))
                cv2.circle(mm, p, 6, OFFSIDE_COLORS[durum], 2, cv2.LINE_AA)
    txt = "top: bilinmiyor"
    if MINIMAP_BALL:                                       # çift kamera: topun saha konumu drone'dan
        if idx in MINIMAP_BALL:
            fx, fy, st = MINIMAP_BALL[idx]
            p = (int((fx + margin) * MINIMAP_PX_PER_M), int((fy + margin) * MINIMAP_PX_PER_M))
            cv2.circle(mm, p, 5, TRACK_COLORS.get(st, TRACK_COLORS[DETECTED]), -1, cv2.LINE_AA)
            cv2.circle(mm, p, 5, (0, 0, 0), 1, cv2.LINE_AA)
            txt = f"top (drone): x={fx:5.1f} m  y={fy:4.1f} m"
    elif idx in track.index and track.status[idx] in TRACK_COLORS and track.status[idx] in DISPLAY_STATUSES:
        fx, fy = model.to_field(np.array([[track.x[idx], track.y[idx]]]))[0]
        if -margin < fx < config.FIELD_LENGTH_M + margin and -margin < fy < config.FIELD_WIDTH_M + margin:
            p = (int((fx + margin) * MINIMAP_PX_PER_M), int((fy + margin) * MINIMAP_PX_PER_M))
            cv2.circle(mm, p, 5, TRACK_COLORS[track.status[idx]], -1, cv2.LINE_AA)
            cv2.circle(mm, p, 5, (0, 0, 0), 1, cv2.LINE_AA)
            txt = f"top: x={fx:5.1f} m  y={fy:4.1f} m"
        elif in_goal_net([fx], [fy])[0]:
            txt = "top: AGDA"
        else:
            txt = "top: saha disi / havada"
    h, w = mm.shape[:2]
    canvas[y0:y0 + h, x1 - w:x1] = mm
    cv2.rectangle(canvas, (x1 - w, y0), (x1, y0 + h), (255, 255, 255), 1)
    if live is not None and heat:
        _outlined(canvas, f"isi haritasi: takim {heat - 1}", (x1 - w + 6, y0 + h - 8), 0.5, (255, 255, 255))
    y = y0 + h
    if on("durum"):
        y += 24
        _outlined(canvas, txt, (x1 - w, y), 0.55, (255, 255, 255))
    _side_texts(canvas, live, idx, x1, y, w, w)


def _pass_net(team: int, idx: int):
    """Takımın o saniyeye kadarki pas ağı (her saniye bir kez hesaplanır)."""
    key = (team, idx // 25)
    if key not in _NET_CACHE:
        if len(_NET_CACHE) > 64:
            _NET_CACHE.clear()
        _NET_CACHE[key] = pass_network(POSS["passes"], POSS["own"], POSS["tracks"], team, upto=idx)
    return _NET_CACHE[key]


def _possession_lines(idx: int) -> list:
    """Sahiplik çubuğu yazıları: o ana kadarki yüzde + topun şimdiki sahibi + pas sayıları."""
    own, ps = POSS["own"], POSS["passes"]
    o = own[(own.frame <= idx) & (own.team >= 0) & ~own.dead]
    if not len(o):
        return [("TOPA SAHIP OLMA: henuz bilinmiyor", (200, 200, 200))]
    share = o.team.value_counts(normalize=True)
    s0, s1 = 100 * share.get(0, 0.0), 100 * share.get(1, 0.0)
    lines = [("TOPA SAHIP OLMA", (200, 200, 200)),
             (f"T0 %{s0:.0f}   -   %{s1:.0f} T1", (255, 255, 255))]
    if POSS.get("uyari"):
        lines.append(("UYARI: " + POSS["uyari"], (0, 165, 255)))
    cur = own[own.frame == idx]
    if len(cur) and cur.owner.iloc[0] >= 0:
        tm = int(cur.team.iloc[0])
        ow = int(cur.owner.iloc[0])
        lines.append((f"top: #{ow if ow >= 0 else '?'} (T{tm})", TEAM_COLORS.get(tm, TEAM_COLORS[2])))
    p = ps[ps.frame <= idx]
    sh = POSS["shots"][POSS["shots"].frame <= idx]
    for tm in (0, 1):
        q, s = p[p.team == tm], sh[sh.team == tm]
        txt = f"T{tm} pas: {int(q.basarili.sum())}/{len(q)} isabetli" if len(q) else f"T{tm}"
        if len(s):
            txt += f"   sut: {len(s)} ({int(s.isabet.sum())} kaleye)"
        if len(q) or len(s):
            lines.append((txt, TEAM_COLORS[tm]))
    return lines


def _side_texts(canvas, live, idx, x1, y, w, width):
    """Mini sahanın altına: diziliş ve en çok koşanlar (menüden açılırsa), yarı saydam kartta."""
    if live is None:
        return
    lines = []
    form = live.formation_at(idx) if on("dizilis") else ""
    if form:
        lines.append(("DIZILIS  " + form, (255, 255, 255)))
    st = OFFSIDE.get(idx) if on("ofsayt") else None
    if on("ofsayt"):
        if st is None:
            lines.append(("OFSAYT: hesaplanamiyor (top / oyuncular bilinmiyor)", (180, 180, 180)))
        else:
            lines.append((f"OFSAYT  T{st.attack_team} hucumda, cizgi: {st.source.translate(ASCII)}", OFFSIDE_LINE_COLOR))
            off = st.players[st.players.durum == "ofsayt"]
            near = st.players[st.players.durum == "kil payi"]
            if len(off):
                lines.append(("ofsayt pozisyonu: " + ", ".join(f"#{r.player_id} ({r.pay_m:+.1f} m)" for r in off.itertuples()),
                              OFFSIDE_COLORS["ofsayt"]))
            if len(near):
                lines.append(("kil payi: " + ", ".join(f"#{r.player_id} ({r.pay_m:+.1f} m)" for r in near.itertuples()),
                              OFFSIDE_COLORS["kil payi"]))
            if not len(off) and not len(near):
                lines.append(("ofsayt pozisyonunda oyuncu yok", (200, 200, 200)))
    if on("sahiplik") and POSS:
        lines += _possession_lines(idx)
    if on("en_cok"):
        lines.append(("EN COK KOSAN", (180, 180, 180)))
        lines += [(f"{k + 1}.  #{DISPLAY_IDS.get(pid, pid) if DISPLAY_IDS else pid}   {d:4.0f} m", TEAM_COLORS.get(team, TEAM_COLORS[2]))
                  for k, (pid, d, team) in enumerate(live.leaders()) if not DISPLAY_IDS or pid in DISPLAY_IDS]
    if not lines:
        return
    x0 = x1 - max(w, width)
    y0 = y + 8
    y1 = y0 + 12 + 26 * len(lines)
    roi = canvas[y0:y1, max(0, x0):x1]
    roi[:] = (roi * 0.2 + np.array((32, 32, 32)) * 0.8).astype(np.uint8)
    for k, (t, c) in enumerate(lines):
        cv2.putText(canvas, t, (x0 + 10, y0 + 26 * (k + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 1, cv2.LINE_AA)


def _outlined(img, txt, org, scale, color):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2 if scale >= 0.6 else 1, cv2.LINE_AA)


class ZoomCamera:
    """
    Yakın görünüm merkezini hedefe doğru yumuşakça kaydırır.
      - Hedef yoksa (top kayıp) olduğu yerde durur; başka bir yere atlamaz.
      - Kare başına en fazla ZOOM_MAX_STEP_FULLRES piksel hareket eder; takipteki
        tek karelik yanlış sıçramalar görüntüyü sahanın öbür ucuna savuramaz.
    """

    def __init__(self):
        self.center = None

    def update(self, target):
        if target is None:
            return self.center
        t = np.array(target, float)
        if self.center is None:
            self.center = t
            return self.center
        step = ZOOM_SMOOTH * (t - self.center)
        n = np.linalg.norm(step)
        if n > ZOOM_MAX_STEP_FULLRES:
            step *= ZOOM_MAX_STEP_FULLRES / n
        self.center = self.center + step
        return self.center


def compose(frame, cands, model_s, gt_xy, s, idx, fps, cam: ZoomCamera, track=None, model=None,
            players_f=None, live=None, right=CANVAS_W):
    """16:9 tuval: üstte tüm panorama, altta topun etrafının yakın görünümü."""
    ann = model_s.draw_pitch(frame, (0, 0, 255), 1) if (on("saha_cizgileri") or track is None) else frame
    if track is None:
        ann = BallDetector.draw(ann, cands, s, gt_xy)
        focus = gt_xy or (cands[0].xy if cands else None)
    else:
        ann = BallDetector.draw(ann, [], s, gt_xy if on("gercek") else None)
        ann = draw_players(ann, players_f, s)
        if on("ofsayt") and model is not None:
            ann = draw_offside(ann, OFFSIDE.get(idx), model, s)
        ann = draw_track(ann, track, idx, s)
        ok = idx in track.index and track.status[idx] in TRACK_COLORS and track.status[idx] in DISPLAY_STATUSES
        focus = (track.x[idx], track.y[idx]) if ok else None   # kayıpsa çerçeve yerinde kalır
        if focus is None and idx in MINIMAP_BALL and model is not None:
            # çift kamera: bu kamera topu göremiyorsa yakın görünüm drone'un saha konumuna yönelir
            # (zemin noktası; havadaki topta birkaç on piksel sapar, kadrajlama için yeterli)
            fx, fy, _ = MINIMAP_BALL[idx]
            focus = tuple(model.to_image(np.array([[fx, fy]]))[0])
    h, w = ann.shape[:2]
    if w / h < 3:
        canvas, text_y, mm_y = _compose_full(ann, cam.update(focus), s), 36, 54
    else:
        canvas, text_y, mm_y = _compose_panorama(ann, cam.update(focus), s)
    return _decorate(canvas, cands, gt_xy, idx, fps, track, model, text_y, mm_y, players_f, live, right)


def _compose_full(ann, center, s):
    """16:9'a yakın kareler (drone): tam ekran + sol altta büyüteç."""
    canvas = cv2.resize(ann, (CANVAS_W, CANVAS_H), interpolation=cv2.INTER_AREA)
    if center is not None:
        h, w = ann.shape[:2]
        r = int(DRONE_ZOOM_HALF_FULLRES * s)
        x0 = int(np.clip(center[0] * s - r, 0, w - 2 * r))
        y0 = int(np.clip(center[1] * s - r, 0, h - 2 * r))
        inset = cv2.resize(ann[y0:y0 + 2 * r, x0:x0 + 2 * r], (DRONE_INSET, DRONE_INSET),
                           interpolation=cv2.INTER_LINEAR)
        fx, fy = CANVAS_W / w, CANVAS_H / h
        if on("buyutec", True):     # büyütecin kaynağını gösteren beyaz çerçeve
            cv2.rectangle(canvas, (int(x0 * fx), int(y0 * fy)), (int((x0 + 2 * r) * fx), int((y0 + 2 * r) * fy)),
                          (255, 255, 255), 2)
        yb = CANVAS_H - BAR_H - 10                    # alt çubuğun üstünde
        if on("buyutec", True):
            canvas[yb - DRONE_INSET:yb, 10:10 + DRONE_INSET] = inset
            cv2.rectangle(canvas, (10, yb - DRONE_INSET), (10 + DRONE_INSET, yb), (255, 255, 255), 2)
    return canvas


def _compose_panorama(ann, center, s):
    """Çok geniş panoramik kareler (yan açı): üstte panorama, altta yakın görünüm."""
    h, w = ann.shape[:2]
    # --- Üst: panorama (tuval genişliğine sığdır)
    pano_h = int(round(h * CANVAS_W / w))
    zoom_h = CANVAS_H - pano_h

    # --- Alt: yakın görünüm bölgesi (ölçeklenmiş kare koordinatında)
    zw = int(ZOOM_W_FULLRES * s)
    zh = int(round(zw * zoom_h / CANVAS_W))
    if center is None:
        center = (w / 2 / s, h / 2 / s)
    x0 = int(np.clip(center[0] * s - zw / 2, 0, w - zw))
    y0 = int(np.clip(center[1] * s - zh / 2, 0, h - zh))
    zoom = cv2.resize(ann[y0:y0 + zh, x0:x0 + zw], (CANVAS_W, zoom_h), interpolation=cv2.INTER_LINEAR)

    pano = cv2.resize(ann, (CANVAS_W, pano_h), interpolation=cv2.INTER_AREA)
    k = CANVAS_W / w
    cv2.rectangle(pano, (int(x0 * k), int(y0 * k)), (int((x0 + zw) * k), int((y0 + zh) * k)), (255, 255, 255), 2)

    canvas = np.vstack([pano, zoom])
    cv2.line(canvas, (0, pano_h), (CANVAS_W, pano_h), (255, 255, 255), 2)
    return canvas, pano_h + 32, pano_h + 10


EVENT_BANNER_SEC = 3.0
EVENT_COLORS = {"GOL": (0, 215, 255), "TAÇ": (255, 255, 255), "KORNER": (0, 165, 255),
                "AUT": (200, 200, 0), "KORNER/AUT": (0, 165, 255)}
# OpenCV yazı tipi Türkçe karakter çizemez
ASCII = str.maketrans("ÇĞİÖŞÜçğıöşü", "CGIOSUcgiosu")


def next_highlight(highlights, idx):
    """idx'ten sonra başlayan ilk highlight'ın başlangıç karesi (yoksa None)."""
    if highlights is None or not len(highlights):
        return None
    later = highlights[highlights.bas_kare > idx]
    return int(later.bas_kare.iloc[0]) if len(later) else None


def draw_highlight(canvas, highlights, idx, fps=25.0):
    """
    Highlight aralığındaysa üstte şerit: puan ve nedeni (Adım 11).
    Değilse küçük ipucu: bir sonraki highlight ne zaman, 'n' ile atlanır.
    """
    if highlights is None or not len(highlights):
        return canvas
    cur = highlights[(highlights.bas_kare <= idx) & (highlights.bit_kare >= idx)]
    if cur.empty or not on("highlight", True):
        return canvas
    r = cur.iloc[0]
    txt = f"HIGHLIGHT   {r.neden}".translate(ASCII)
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    x = (canvas.shape[1] - tw) // 2
    cv2.rectangle(canvas, (x - 12, 12), (x + tw + 12, 12 + th + 16), (0, 170, 255), -1)
    cv2.putText(canvas, txt, (x, 12 + th + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
    return canvas


LABELED_EVENTS: list = []               # (kare, olay): elle etiketlenmiş olaylar (halı saha), main() doldurur


def load_labeled_events(source) -> list:
    """Kullanıcının elle etiketlediği goller (src/events/labeled.py): sistem çıktısı değil, ayrı renkte gösterilir."""
    from src.events.labeled import labeled_goals
    return [(int(round(t * source.fps)), "GOL") for t in labeled_goals(source.video.stem)]


def draw_labeled(canvas, idx, fps):
    """Elle etiketlenmiş olay: olay anından itibaren EVENT_BANNER_SEC boyunca yeşil yazı + açıklama."""
    for f, ev in LABELED_EVENTS:
        if f <= idx < f + EVENT_BANNER_SEC * fps:
            for txt, sc, th, dy in ((ev + "!", 2.0, 5, 0), ("elle etiketlenmis", 0.9, 2, 48)):
                (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, sc, th)
                x, y = (canvas.shape[1] - tw) // 2, canvas.shape[0] // 2 + dy
                cv2.putText(canvas, txt, (x, y), cv2.FONT_HERSHEY_DUPLEX, sc, (0, 0, 0), th + 6, cv2.LINE_AA)
                cv2.putText(canvas, txt, (x, y), cv2.FONT_HERSHEY_DUPLEX, sc, (90, 230, 90), th, cv2.LINE_AA)
            break
    return canvas


def draw_events(canvas, events, idx, fps):
    """Olay anından sonra EVENT_BANNER_SEC boyunca büyük yazı + sol altta olay listesi."""
    canvas = draw_labeled(canvas, idx, fps)
    if events is None or not len(events):
        return canvas
    past = events[events.frame <= idx]
    if on("olay_liste"):
        for k, r in enumerate(past.tail(4).itertuples()):
            txt = f"{r.t_sec:5.1f}s  {r.event}".translate(ASCII)
            y = canvas.shape[0] - BAR_H - 14 - 24 * (min(len(past), 4) - 1 - k)
            _outlined(canvas, txt, (12, y), 0.6, (255, 255, 255))
    recent = past[past.frame > idx - EVENT_BANNER_SEC * fps]
    if len(recent) and on("olay_yazi", True):
        r = recent.iloc[-1]
        txt = (r.event + "!").translate(ASCII)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 2.2, 5)
        x, y = (canvas.shape[1] - tw) // 2, canvas.shape[0] // 2 + th // 2
        cv2.putText(canvas, txt, (x, y), cv2.FONT_HERSHEY_DUPLEX, 2.2, (0, 0, 0), 12, cv2.LINE_AA)
        cv2.putText(canvas, txt, (x, y), cv2.FONT_HERSHEY_DUPLEX, 2.2, EVENT_COLORS.get(r.event, (255, 255, 255)),
                    5, cv2.LINE_AA)
    return canvas


def _decorate(canvas, cands, gt_xy, idx, fps, track, model, text_y, mm_y, players_f=None, live=None,
              right=CANVAS_W):
    """Durum yazısı + (takip modunda) kuşbakışı mini saha."""
    hit = ""
    if track is None:
        if gt_xy and cands:
            d = np.hypot(cands[0].x - gt_xy[0], cands[0].y - gt_xy[1])
            hit = "  |  en iyi aday: DOGRU" if d <= 12 else "  |  en iyi aday: yanlis"
        label = f"kare {idx}  t={idx / fps:5.1f}s  aday={len(cands)}{hit}"
    else:
        st = track.status[idx] if idx in track.index else "lost"
        st_tr = {"detected": "goruldu", "predicted": "TAHMIN", "lost": "kayip", "uncertain": "belirsiz",
                 "held": "OYUNCUDA"}[st]
        if gt_xy and st in ("detected", "predicted", "held"):
            d = np.hypot(track.x[idx] - gt_xy[0], track.y[idx] - gt_xy[1])
            hit = "  |  DOGRU" if d <= 12 else "  |  yanlis"
        label = f"kare {idx}  t={idx / fps:5.1f}s  top: {st_tr}{hit}"
    if on("durum") or track is None:
        _outlined(canvas, label, (12, text_y), 0.7, (255, 255, 255))
    if track is not None and model is not None:
        draw_minimap(canvas, track, idx, model, (right - 10, mm_y), players_f, live)
    return canvas


def var_view(source, idx, ball_track, tracks):
    """
    O anki kare için VAR incelemesi; demonun KENDİ penceresinde gösterilecek kart (ayrı pencere
    açılmaz). Yan kamerada çizgi kararı verilemez: aynı anı çeken drone varsa karar ondan.
    Dönüş: (kart resmi, kapat düğmesi dikdörtgeni). Resim data/output/var/ altına da kaydedilir.
    """
    from src.extensions.var import analyze_multi, decide, var_card

    mine, dec, note = decide(source, idx, ball_track, tracks)
    card, close = var_card(dec, CANVAS_W, CANVAS_H - BAR_H, note)
    path = config.OUTPUT_DIR / "var" / f"var_{source.video.stem}_{idx / source.fps:.1f}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), card)
    return card, close


def prefetch(gen, size: int = 16):
    """
    Kareleri ayrı bir iş parçacığında önceden okur: video çözme (decode) ile çizim aynı
    anda yürür. OpenCV çözme/boyutlandırma sırasında GIL'i bıraktığı için gerçekten paralel.
    """
    q: queue.Queue = queue.Queue(maxsize=size)
    stop = threading.Event()
    END = object()

    def worker():
        try:
            for item in gen:
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    return
        finally:
            q.put(END)

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    try:
        while True:
            item = q.get()
            if item is END:
                return
            yield item
    finally:
        stop.set()


def main():
    ap = argparse.ArgumentParser(description="FutbolAI görsel demo")
    ap.add_argument("--camera", choices=list(config.TEST_VIDEOS), default="wide",
                    help="wide: yan açı, drone: üst açı")
    ap.add_argument("--video", default=None, help="Varsayılan: kameranın test videosu")
    ap.add_argument("--is", dest="isci", type=int, default=None,
                    help=f"İlk hazırlıkta kaç işlemci çekirdeği kullanılsın (varsayılan {config.N_WORKERS})")
    ap.add_argument("--start", type=float, default=0, help="Başlangıç saniyesi")
    ap.add_argument("--seconds", type=float, default=None, help="Kaç saniye oynatılsın")
    ap.add_argument("--save", action="store_true", help="data/output/demo_<kamera>.mp4 olarak kaydet")
    ap.add_argument("--no-window", action="store_true", help="Pencere açma (sadece kayıt)")
    ap.add_argument("--mode", choices=["takip", "adaylar"], default="takip")
    ap.add_argument("--gizle-gercek", action="store_true", help="Gerçek top konumunu gösterme")
    ap.add_argument("--ids-gizle", action="store_true", help="Oyuncu numaralarını gösterme")
    ap.add_argument("--gol", action="store_true", help="Gol içeren ikinci test klibini aç")
    ap.add_argument("--ofsayt", action="store_true", help="Canlı ofsayt çizgisi açık başlasın (menüden de açılır)")
    ap.add_argument("--ac", default="", metavar="AYARLAR",
                    help="Menü ayarlarını açık başlat, ör. --ac sahiplik,pas_agi=1,numara")
    ap.add_argument("--ekran-goruntusu", type=float, default=None, metavar="SANIYE",
                    help="O anın arayüzlü görüntüsünü (menü kapalı / açık) kaydet ve çık")
    args = ap.parse_args()
    if args.isci:
        config.N_WORKERS = args.isci
    ui = Ui(CANVAS_W, CANVAS_H, bar_h=BAR_H)
    global SETTINGS, DISPLAY_STATUSES
    SETTINGS = ui.settings                      # menü tık kutuları doğrudan bu sözlüğü değiştirir
    if args.ids_gizle:
        SETTINGS["numara"] = False
    if args.ofsayt:
        SETTINGS["ofsayt"] = True
    for item in filter(None, args.ac.split(",")):
        k, _, v = item.partition("=")
        SETTINGS[k.strip()] = int(v) if v else True

    video = args.video or (config.GOAL_VIDEOS if args.gol else config.TEST_VIDEOS)[args.camera]
    from src.preprocessing.manual_calibration import ensure_calibration
    ensure_calibration(video)                  # yeni video ilk kez açılıyorsa: saha ölçüsü + kalibrasyon (bir kez)
    print("Video hazırlanıyor (ilk seferde sabitleme/arka plan hesaplanır, birkaç dakika sürebilir)...")
    source = VideoSource(video)
    s, info = source.scale, source.info
    DISPLAY_STATUSES = tuple(source.camera.get("DISPLAY_BALL_STATUSES"))
    model = source.field_model()
    det = BallDetector.for_source(source)
    gt = None
    if not args.gizle_gercek:
        try:
            gt = load_ball_gt(video, source)
        except (ValueError, FileNotFoundError):
            pass
    track = None
    forms = None
    highlights = None
    players_by_frame = {}
    events = None
    if args.mode == "takip":
        # Bütün analiz src/pipeline.analyze'da (rapor ve main.py ile aynı hesap)
        from src.pipeline import analyze, summary_lines
        R = analyze(source)
        for line in summary_lines(R):
            print(line)
        tracks, ball_track, forms, events = R["tracks"], R["ball_track"], R["forms"], R["events"]
        if not R.get("ball_validated", True):
            # top takibi bu video için ölçülmedi: topa bağlı görseller kapalı başlar (menüden açılabilir)
            asked = {item.partition("=")[0].strip() for item in filter(None, args.ac.split(","))}
            for k in ("buyutec", "olay_yazi", "sahiplik", "pas_agi", "sut", "olay_liste", "ofsayt"):
                if k not in asked:
                    SETTINGS[k] = 0 if k == "pas_agi" else False
            print("Not: bu video için olaylar ve topa sahip olma doğrulanmadı; kapalı başlıyor (m: menü).")
        if source.camera.name == "genel":
            LABELED_EVENTS[:] = load_labeled_events(source)
            # yeni videolarda kutular takımın kendi forma renginde (SoccerTrack'te sabit kırmızı / mavi palet)
            from src.detection.player_detector import detect_video_players, team_display_colors
            TEAM_COLORS.update(team_display_colors(detect_video_players(source)))
        highlights = R["highlights"]
        players_by_frame = dict(tuple(R["shown"].groupby("frame")))
        track = ball_track.set_index("frame")
        MINIMAP_BALL.update(R["minimap_ball"])
        POSS.update(own=R["own"], passes=R["passes"], tracks=R["poss_tracks"], shots=R["shots"])
        if R["poss_warning"]:
            POSS["uyari"] = R["poss_warning"]
        DISPLAY_IDS.update(R["display_ids"])
        OFFSIDE.update(R["offside"])
        om = R["offside_moments"]
        print(f"Potansiyel ofsayt anları ({len(om)}):")
        print(om.round(1).to_string(index=False) if len(om) else "  (yok)")
    model_s = model.scaled(s)

    # Gerçek zaman (drone dosyası yanlış fps bildiriyor): --start iki kamerada aynı anı açar
    start = int(args.start * source.fps)
    end = start + int(args.seconds * source.fps) if args.seconds else None
    writer = VideoWriter(config.OUTPUT_DIR / f"demo_{source.camera.name}.mp4", source.fps) if args.save else None
    win = "FutbolAI demo (bosluk: duraklat, q: cik)"
    if not args.no_window:
        # WINDOW_NORMAL: pencere boyutlandırılabilir, görüntü pencereye ölçeklenir
        # (Windows ekran ölçeklemesinde taşma olmaz); KEEPRATIO: oran korunur
        cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(win, CANVAS_W, CANVAS_H)
        cv2.setMouseCallback(win, ui.on_mouse)
    cam = ZoomCamera()
    paused = False
    live = LiveStats(MINIMAP_MARGIN_M, forms, source.fps) if track is not None else None
    dur = info.frame_count / source.fps

    if args.ekran_goruntusu is not None:                 # sunum / rapor için ekran görüntüsü
        idx0 = int(args.ekran_goruntusu * source.fps)
        for idx, frame in source.frames(start_frame=max(0, idx0 - 60), end_frame=idx0 + 1):
            if live is not None:
                live.add(players_by_frame.get(idx))
            out = compose(frame.copy(), [], model_s, None, s, idx, source.fps, cam, track, model,
                          players_by_frame.get(idx), live, ui.content_right)
        out = draw_highlight(draw_events(out, events, idx0, source.fps), highlights, idx0, source.fps)
        for opened in (False, True):
            ui.open = opened
            o = compose(frame.copy(), [], model_s, None, s, idx0, source.fps, cam, track, model,
                        players_by_frame.get(idx0), live, ui.content_right)
            o = draw_highlight(draw_events(o, events, idx0, source.fps), highlights, idx0, source.fps)
            o = ui.draw(o, idx0 / source.fps, dur, True, events if on("olay_yazi", True) else None, highlights, source.fps)
            path = config.OUTPUT_DIR / f"ekran_{source.camera.name}_{args.ekran_goruntusu:.0f}s_{'menu' if opened else 'sade'}.png"
            cv2.imwrite(str(path), o)
            print("Kaydedildi:", path)
        return

    var_card_img, var_close = None, None
    pass_panel, pass_open = PassPanel(TEAM_COLORS), False
    jump_to = None
    while True:
        t_ref, f_ref = time.perf_counter(), start          # gerçek zaman saati (duraklatınca / atlayınca sıfırlanır)
        for idx, frame in prefetch(source.frames(start_frame=start, end_frame=end)):
            if live is not None:
                live.add(players_by_frame.get(idx))
            # Gerçek zamanın gerisinde kalındıysa bu kareyi çizme (video yavaşlamasın)
            behind = (time.perf_counter() - t_ref) - (idx - f_ref) / source.fps
            if not args.no_window and not writer and not paused and behind > 2 / source.fps:
                continue
            cands = det.detect_candidates(frame) if track is None else []
            gt_xy = None
            if gt is not None and idx in gt.index:
                g = gt.loc[idx]
                if not np.isnan(g.x):   # drone'da bazı kareler etiketsiz
                    gt_xy = (float(g.x), float(g.y))

            def overlay(shown):
                """VAR kartı ya da pas haritası açıksa videonun yerine (alt çubuk kalır) + tıklama alanları."""
                if var_card_img is not None:
                    shown[:var_card_img.shape[0]] = var_card_img
                    ui.add_hit(var_close, ("var_close",))
                elif pass_open:
                    pass_panel.warning = POSS.get("uyari", "")
                    pimg, phits = pass_panel.render(CANVAS_W, CANVAS_H - BAR_H, POSS["passes"], POSS["tracks"],
                                                    idx, idx / source.fps)
                    shown[:pimg.shape[0]] = pimg
                    for h in phits:
                        ui.add_hit(h[:4], h[4])
                return shown

            def render():
                o = compose(frame.copy(), cands, model_s, gt_xy, s, idx, source.fps, cam, track, model,
                            players_by_frame.get(idx), live, ui.content_right)
                o = draw_events(o, events, idx, source.fps)
                return draw_highlight(o, highlights, idx, source.fps)

            out = render()
            if writer:
                writer.write(out)
            if args.no_window:
                continue
            cv2.imshow(win, overlay(ui.draw(out.copy(), idx / source.fps, dur, paused, events if on("olay_yazi", True) else None, highlights, source.fps)))
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:   # pencere X ile kapatıldı
                break
            while True:
                if paused:
                    wait = 30
                else:                                   # bir sonraki karenin zamanına kadar bekle
                    wait = int(1000 * ((idx + 1 - f_ref) / source.fps - (time.perf_counter() - t_ref)))
                    wait = max(1, min(wait, 100))
                key = cv2.waitKey(wait) & 0xFF
                acts = ui.pop_actions()
                if key == ord("q") or (key == 27 and var_card_img is None):
                    paused = None
                    break
                if key == ord("m"):
                    acts.append(("menu_key",))
                if key == ord("n"):
                    acts.append(("next",))
                if key == ord("v"):
                    acts.append(("var",))
                if key == ord("p"):
                    acts.append(("pass",))
                if key == ord("o") and pass_open:              # pas haritası: sıradaki oyuncu
                    acts.append(("pp_next",))
                if key == ord(" "):
                    acts.append(("play",))
                redraw = False
                for a in acts:
                    if a[0] == "redraw":
                        redraw = True
                    elif a[0] == "menu_key":
                        ui.open = not ui.open
                        redraw = True
                    elif a[0] == "play":
                        paused = not paused
                        if not paused:                          # oynatınca pas haritası kapanır (video görünsün)
                            pass_open = False
                        redraw = True
                        t_ref, f_ref = time.perf_counter(), idx + 1
                    elif a[0] == "next":
                        jump_to = next_highlight(highlights, idx)
                    elif a[0] == "var" and track is not None:
                        paused = True
                        if var_card_img is None:
                            busy = out.copy()               # hesaplanırken kullanıcıya bilgi
                            cv2.rectangle(busy, (CANVAS_W // 2 - 190, CANVAS_H // 2 - 40),
                                          (CANVAS_W // 2 + 190, CANVAS_H // 2 + 30), (30, 30, 30), -1)
                            cv2.putText(busy, "VAR inceleniyor...", (CANVAS_W // 2 - 160, CANVAS_H // 2 + 8),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2, cv2.LINE_AA)
                            cv2.imshow(win, busy)
                            cv2.waitKey(1)
                            var_card_img, var_close = var_view(source, idx, ball_track, tracks)
                        else:
                            var_card_img = None                 # ikinci basış: kapat
                        redraw = True
                    elif a[0] == "var_close":
                        var_card_img = None
                        redraw = True
                    elif a[0] == "pass" and POSS:
                        pass_open = not pass_open
                        var_card_img = None
                        paused = True if pass_open else paused
                        redraw = True
                    elif a[0] == "pass_close":
                        pass_open = False
                        redraw = True
                    elif pass_panel.handle(a):
                        redraw = True
                    elif a[0] == "seek":
                        jump_to = int(a[1] * info.frame_count)
                if jump_to is not None:
                    var_card_img, pass_open = None, False
                    break
                if key == 27 and var_card_img is not None:      # Esc: VAR'ı kapat (programı değil)
                    var_card_img, redraw, key = None, True, 0
                if key == 27 and pass_open:                      # Esc: pas haritasını kapat
                    pass_open, redraw, key = False, True, 0
                if redraw:
                    out = render()
                    shown = overlay(ui.draw(out.copy(), idx / source.fps, dur, paused, events if on("olay_yazi", True) else None, highlights, source.fps))
                    cv2.imshow(win, shown)
                if not paused or key == ord("d"):
                    if key == ord("d"):
                        t_ref, f_ref = time.perf_counter(), idx + 1
                    break
            if paused is None or jump_to is not None:
                break

        if jump_to is None:
            break
        start, jump_to = jump_to, None                  # seçilen andan yeniden oynat
        end = None
        cam = ZoomCamera()

    if writer:
        writer.release()
        # OpenCV'nin mp4v çıktısı bazı oynatıcılarda (PowerPoint, WhatsApp) açılmaz:
        # her yerde oynayan H.264 formatına çevir
        tmp = writer.path.with_name(writer.path.stem + "_tmp.mp4")
        writer.path.replace(tmp)
        try:
            _run_ffmpeg(["-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(writer.path)])
            tmp.unlink()
        except RuntimeError:
            tmp.replace(writer.path)
        print(f"Kaydedildi: {writer.path}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
