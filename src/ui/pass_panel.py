"""
Pas haritası paneli (demo penceresinin İÇİNDE açılır; alt çubukta "PAS" düğmesi ya da p tuşu).

İki görünüm (üstte düğme):
  - OKLAR: her pas, GERÇEKTEN atıldığı yerden alındığı yere ok. Okun başında pası atan, ucunda
    pası alan oyuncunun numarası; top kaybında çarpı. (İlk sürümde oklar oyuncuların ORTALAMA
    konum dairelerinden kopuk görünüyordu: daire maç boyu ortalama yer, ok pasın atıldığı yer.)
  - AĞ: pas ağı. Oyuncu, pas verip aldığı yerlerin ortalamasında daire (büyüklük = pasa karışma);
    aralarındaki başarılı pas sayısı çizgi kalınlığı.
Sağda: takım istatistikleri ve tıklanabilir oyuncu listesi. Oyuncu seçiliyken (listeden ya da
sahadan tıklayarak): yalnız onun verdiği (düz) ve aldığı (kesikli) paslar + pas grafiği (kime /
kimden kaç pas, isabet, top kaybı). Takım düğmeleri: Hepsi / T0 / T1.
Çizim saf OpenCV; panel kendi tıklama alanlarını döndürür (Ui.add_hit ile bağlanır).
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

import config

FONT = cv2.FONT_HERSHEY_SIMPLEX
BG = (28, 28, 28)
TEXT = (235, 235, 235)
MUTED = (150, 150, 150)
ACCENT = (0, 200, 255)
LOST = (150, 150, 150)
PITCH = (58, 110, 58)
LINE = (215, 215, 215)
GOOD = (80, 220, 80)
BAD = (70, 70, 230)
LABEL_MAX_PASSES = 40          # tüm paslar görünürken bundan fazlaysa numaralar yazılmaz (kalabalık)


def _label(pid) -> str:
    return f"#{int(pid)}" if pid >= 0 else "#?"


def _txt(img, s, org, col=TEXT, sc=0.45, th=1):
    cv2.putText(img, s, org, FONT, sc, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, sc, col, th, cv2.LINE_AA)


def _arrow(img, p0, p1, color, th=2, dashed=False):
    L = max(1.0, float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])))
    tip = min(0.35, 14.0 / L)
    if dashed:
        n = max(2, int(L // 10))
        for k in range(0, n - 1, 2):
            a = (int(p0[0] + (p1[0] - p0[0]) * k / n), int(p0[1] + (p1[1] - p0[1]) * k / n))
            b = (int(p0[0] + (p1[0] - p0[0]) * (k + 1) / n), int(p0[1] + (p1[1] - p0[1]) * (k + 1) / n))
            cv2.line(img, a, b, color, th, cv2.LINE_AA)
        q = (int(p0[0] + (p1[0] - p0[0]) * (1 - min(0.9, 20 / L))), int(p0[1] + (p1[1] - p0[1]) * (1 - min(0.9, 20 / L))))
        cv2.arrowedLine(img, q, p1, color, th, cv2.LINE_AA, tipLength=0.7)
    else:
        cv2.arrowedLine(img, p0, p1, color, th, cv2.LINE_AA, tipLength=tip)


class PassPanel:
    def __init__(self, team_colors: dict):
        self.team_colors = team_colors
        self.team = -1                 # -1: hepsi
        self.player = None
        self.view = "oklar"            # "oklar" | "ag"
        self.warning = ""              # ör. tek yan kamerada: pas tespiti güvenilir değil
        self.order: list = []          # listedeki oyuncu sırası (o tuşu: sıradakini seç)
        self.hits: list = []           # (x0, y0, x1, y1, eylem)

    # --- eylemler (demo döngüsünden) --------------------------------------
    def handle(self, act) -> bool:
        """Panelin kendi eylemi ise uygular ve True döner."""
        if act[0] == "pp_team":
            self.team, self.player = act[1], None
        elif act[0] == "pp_player":
            self.player = None if self.player == act[1] else act[1]
        elif act[0] == "pp_clear":
            self.player = None
        elif act[0] == "pp_view":
            self.view = act[1]
        elif act[0] == "pp_next":                      # klavye: listedeki sıradaki oyuncu
            if self.order:
                k = self.order.index(self.player) + 1 if self.player in self.order else 0
                self.player = self.order[k % len(self.order)]
        else:
            return False
        return True

    # --- çizim -----------------------------------------------------------
    def render(self, width: int, height: int, ps: pd.DataFrame, tracks: pd.DataFrame, idx: int,
               t_sec: float) -> tuple[np.ndarray, list]:
        img = np.full((height, width, 3), BG, np.uint8)
        self.hits = []
        L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
        side_w = 420
        m = 3.0
        ppm = min((width - side_w - 40) / (L + 2 * m), (height - 90) / (W + 2 * m))
        ox, oy = 20, 70
        self.T = lambda x, y: (int(ox + (x + m) * ppm), int(oy + (y + m) * ppm))
        pw, ph = int((L + 2 * m) * ppm), int((W + 2 * m) * ppm)
        cv2.rectangle(img, (ox, oy), (ox + pw, oy + ph), PITCH, -1)
        self._pitch_lines(img, self.T, ppm)

        p_all = ps[ps.frame <= idx]
        p = p_all if self.team not in (0, 1) else p_all[p_all.team == self.team]
        team_of = self._team_of(p_all)
        self._header(img, width, t_sec)
        if self.view == "ag":
            self._network(img, p, team_of)
        else:
            self._arrows(img, p, team_of)
        self._side(img, width - side_w, oy, side_w - 20, p, p_all, team_of)
        if self.player is None:
            _txt(img, "Bir oyuncunun paslarini gormek icin: sahadaki numarasina ya da sagdaki listeye tikla  (o tusu: siradaki)",
                 (ox + 10, oy + 22), (255, 255, 255), 0.5, 1)
        if self.warning:
            _txt(img, "UYARI: " + self.warning, (ox + 10, oy + ph - 12), (0, 165, 255), 0.6, 2)
        return img, self.hits

    def _header(self, img, width, t_sec):
        _txt(img, "PAS HARITASI", (20, 40), TEXT, 0.9, 2)
        cv2.putText(img, f"0 - {int(t_sec // 60):02d}:{int(t_sec % 60):02d}", (250, 40), FONT, 0.6, MUTED, 1, cv2.LINE_AA)
        x = 360
        for team, name in ((-1, "Hepsi"), (0, "T0"), (1, "T1")):
            col = self.team_colors.get(team, ACCENT) if team >= 0 else ACCENT
            x = self._button(img, x, name, col, self.team == team, ("pp_team", team))
        x += 30
        for v, name in (("oklar", "Oklar"), ("ag", "Pas agi")):
            x = self._button(img, x, name, TEXT, self.view == v, ("pp_view", v))
        cx0 = width - 150
        cv2.rectangle(img, (cx0, 18), (width - 20, 50), (90, 90, 230), 1, cv2.LINE_AA)
        cv2.putText(img, "X  Kapat", (cx0 + 14, 41), FONT, 0.6, (120, 120, 255), 1, cv2.LINE_AA)
        self.hits.append((cx0, 18, width - 20, 50, ("pass_close",)))

    def _button(self, img, x, name, col, sel, act) -> int:
        (tw, _), _ = cv2.getTextSize(name, FONT, 0.6, 1)
        cv2.rectangle(img, (x, 18), (x + tw + 24, 50), col, -1 if sel else 1, cv2.LINE_AA)
        cv2.putText(img, name, (x + 12, 41), FONT, 0.6, (20, 20, 20) if sel else col, 2 if sel else 1, cv2.LINE_AA)
        self.hits.append((x, 18, x + tw + 24, 50, act))
        return x + tw + 36

    @staticmethod
    def _team_of(p: pd.DataFrame) -> dict:
        """Oyuncu -> takım: verdiği paslardan ve başarıyla aldığı paslardan (çoğunluk)."""
        rows = pd.concat([p[["from_player", "team"]].rename(columns={"from_player": "pid"}),
                          p[p.basarili][["to_player", "team"]].rename(columns={"to_player": "pid"})])
        return rows.groupby("pid").team.agg(lambda s: int(s.mode().iloc[0])).to_dict() if len(rows) else {}

    # --- OKLAR: pasın gerçek yeri -----------------------------------------
    def _arrows(self, img, p, team_of):
        T = self.T
        if self.player is None:
            labels = len(p) <= LABEL_MAX_PASSES
            for r in p.itertuples():
                col = self.team_colors.get(int(r.team), MUTED)
                a, b = T(r.x0, r.y0), T(r.x1, r.y1)
                _arrow(img, a, b, col if r.basarili else LOST, 2 if r.basarili else 1)
                cv2.circle(img, a, 4, col, -1, cv2.LINE_AA)
                if not r.basarili:
                    cv2.drawMarker(img, b, LOST, cv2.MARKER_TILTED_CROSS, 10, 2)
                if labels:
                    _txt(img, _label(r.from_player), (a[0] - 10, a[1] - 7), col, 0.4)
                    if r.basarili:
                        _txt(img, _label(r.to_player), (b[0] + 4, b[1] - 4), col, 0.4)
                # okun başı (pası atan) ve ucu (alan) tıklanabilir: o oyuncuyu seç
                self.hits.append((a[0] - 9, a[1] - 18, a[0] + 9, a[1] + 9, ("pp_player", int(r.from_player))))
                if r.basarili:
                    self.hits.append((b[0] - 9, b[1] - 14, b[0] + 30, b[1] + 9, ("pp_player", int(r.to_player))))
            return
        me = self.player
        out = p[p.from_player == me]
        inc = p[(p.to_player == me) & p.basarili]
        mycol = self.team_colors.get(team_of.get(me, -1), ACCENT)
        for r in inc.itertuples():                      # aldığı paslar: kesikli, ucunda kendisi
            a, b = T(r.x0, r.y0), T(r.x1, r.y1)
            _arrow(img, a, b, (210, 210, 210), 2, dashed=True)
            cv2.circle(img, a, 6, self.team_colors.get(int(r.team), MUTED), -1, cv2.LINE_AA)
            _txt(img, _label(r.from_player), (a[0] - 12, a[1] - 9), TEXT, 0.45)
            self._me(img, b, mycol)
        for r in out.itertuples():                      # verdiği paslar: düz, başında kendisi
            a, b = T(r.x0, r.y0), T(r.x1, r.y1)
            _arrow(img, a, b, GOOD if r.basarili else BAD, 3)
            if r.basarili:
                cv2.circle(img, b, 6, mycol, -1, cv2.LINE_AA)
                _txt(img, _label(r.to_player), (b[0] + 6, b[1] - 6), TEXT, 0.45)
            else:
                cv2.drawMarker(img, b, BAD, cv2.MARKER_TILTED_CROSS, 14, 3)
            self._me(img, a, mycol)

    def _me(self, img, c, col):
        cv2.circle(img, c, 10, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(img, c, 8, col, -1, cv2.LINE_AA)
        _txt(img, _label(self.player), (c[0] - 12, c[1] - 14), (255, 255, 255), 0.5, 1)

    # --- AĞ: ortalama konumlar + pas sayıları -----------------------------
    def _network(self, img, p, team_of):
        T = self.T
        made = p[["from_player", "x0", "y0"]].set_axis(["pid", "x", "y"], axis=1)
        got = p[p.basarili][["to_player", "x1", "y1"]].set_axis(["pid", "x", "y"], axis=1)
        pos = pd.concat([made, got]).groupby("pid")[["x", "y"]].mean()
        n = pd.concat([made.pid, got.pid]).value_counts()
        ok = p[p.basarili]
        e = ok.assign(a=np.minimum(ok.from_player, ok.to_player), b=np.maximum(ok.from_player, ok.to_player))
        edges = e.groupby(["a", "b"]).size()
        for (a, b), k in edges.items():
            if a not in pos.index or b not in pos.index:
                continue
            sel = self.player is not None and self.player in (a, b)
            dim = self.player is not None and not sel
            col = self.team_colors.get(team_of.get(a, -1), MUTED)
            col = tuple(int(v * 0.35) for v in col) if dim else ((255, 255, 255) if sel else col)
            cv2.line(img, T(*pos.loc[a]), T(*pos.loc[b]), col, min(9, 1 + 2 * int(k)), cv2.LINE_AA)
        for pid, (x, y) in pos.iterrows():
            c = T(x, y)
            rad = int(7 + min(10, n.get(pid, 0)))
            col = self.team_colors.get(team_of.get(pid, -1), MUTED)
            sel = self.player == pid
            dim = self.player is not None and not sel
            cv2.circle(img, c, rad + (4 if sel else 0), (255, 255, 255) if sel else (0, 0, 0), 2, cv2.LINE_AA)
            cv2.circle(img, c, rad, tuple(int(v * 0.45) for v in col) if dim else col, -1, cv2.LINE_AA)
            _txt(img, _label(pid), (c[0] - 12, c[1] - rad - 5), MUTED if dim else TEXT, 0.45)
            self.hits.append((c[0] - rad - 4, c[1] - rad - 4, c[0] + rad + 4, c[1] + rad + 4, ("pp_player", int(pid))))

    # --- sağ sütun -------------------------------------------------------
    def _side(self, img, x0, y0, w, p, p_all, team_of):
        y = y0 + 10
        put = lambda s, yy, col=TEXT, sc=0.6, th=1: cv2.putText(img, s, (x0, yy), FONT, sc, col, th, cv2.LINE_AA)
        if self.player is None:
            put("TAKIM PASLARI", y + 20, MUTED, 0.55)
            y += 48
            for tm in (0, 1):
                q = p_all[p_all.team == tm]
                if not len(q):
                    continue
                ok = int(q.basarili.sum())
                put(f"T{tm}: {ok}/{len(q)} isabetli (%{100 * ok / len(q):.0f})", y,
                    self.team_colors.get(tm, TEXT), 0.6, 2)
                y += 30
            y += 16
            put("OYUNCULAR (tikla: paslarini gor)", y, MUTED, 0.5)
            y += 10
            made = p.from_player.value_counts()
            got = p[p.basarili].to_player.value_counts()
            inv = (made.add(got, fill_value=0)).sort_values(ascending=False).head(14)
            self.order = [int(i) for i in inv.index]
            for pid, _ in inv.items():
                col = self.team_colors.get(team_of.get(pid, -1), TEXT)
                y += 26
                put(f"{_label(pid):>4}  T{team_of.get(pid, '?')}   verdi {int(made.get(pid, 0))}  aldi {int(got.get(pid, 0))}",
                    y, col, 0.5)
                self.hits.append((x0, y - 19, x0 + w, y + 6, ("pp_player", int(pid))))
            y += 34
            put("Ok basi: pasi atan, ucu: alan", y, MUTED, 0.45)
            cv2.drawMarker(img, (x0 + 6, y + 18), LOST, cv2.MARKER_TILTED_CROSS, 10, 2)
            cv2.putText(img, "top kaybi (rakibe gitti)", (x0 + 20, y + 23), FONT, 0.45, MUTED, 1, cv2.LINE_AA)
            return
        me = self.player
        out = p_all[p_all.from_player == me]
        inc = p_all[(p_all.to_player == me) & p_all.basarili]
        tm = team_of.get(me, -1)
        col = self.team_colors.get(tm, TEXT)
        put(f"OYUNCU {_label(me)}" + (f"  (T{tm})" if tm >= 0 else ""), y + 22, col, 0.75, 2)
        y += 56
        ok = int(out.basarili.sum())
        put(f"Verdigi pas: {len(out)}   isabetli: {ok}" + (f" (%{100 * ok / len(out):.0f})" if len(out) else ""), y)
        y += 28
        put(f"Aldigi pas: {len(inc)}    top kaybi: {len(out) - ok}", y)
        if len(out):
            y += 28
            put(f"Ort. pas uzunlugu: {out.uzunluk_m.mean():.0f} m", y, MUTED, 0.5)
        y += 38
        y = self._bars(img, x0, y, w, "KIME PAS VERDI", out[out.basarili].to_player, GOOD)
        y = self._bars(img, x0, y + 10, w, "KIMDEN PAS ALDI", inc.from_player, (200, 200, 200))
        put("Duz ok: verdigi, kesikli: aldigi", y + 8, MUTED, 0.45)
        cv2.rectangle(img, (x0, y + 22), (x0 + 170, y + 52), ACCENT, 1, cv2.LINE_AA)
        cv2.putText(img, "Secimi kaldir", (x0 + 14, y + 44), FONT, 0.55, ACCENT, 1, cv2.LINE_AA)
        self.hits.append((x0, y + 22, x0 + 170, y + 52, ("pp_clear",)))

    def _bars(self, img, x0, y, w, title, who: pd.Series, col) -> int:
        cv2.putText(img, title, (x0, y), FONT, 0.5, MUTED, 1, cv2.LINE_AA)
        y += 12
        vc = who.value_counts().head(6)
        if not len(vc):
            cv2.putText(img, "-", (x0, y + 22), FONT, 0.5, MUTED, 1, cv2.LINE_AA)
            return y + 34
        mx = vc.max()
        for pid, n in vc.items():
            bw = int((w - 120) * n / mx)
            cv2.putText(img, _label(pid), (x0, y + 20), FONT, 0.5, TEXT, 1, cv2.LINE_AA)
            cv2.rectangle(img, (x0 + 60, y + 6), (x0 + 60 + bw, y + 24), col, -1)
            cv2.putText(img, str(int(n)), (x0 + 68 + bw, y + 21), FONT, 0.5, TEXT, 1, cv2.LINE_AA)
            self.hits.append((x0, y + 4, x0 + w, y + 26, ("pp_player", int(pid))))
            y += 26
        return y + 8

    @staticmethod
    def _pitch_lines(img, T, ppm):
        L, W = config.FIELD_LENGTH_M, config.FIELD_WIDTH_M
        cv2.rectangle(img, T(0, 0), T(L, W), LINE, 1, cv2.LINE_AA)
        cv2.line(img, T(L / 2, 0), T(L / 2, W), LINE, 1, cv2.LINE_AA)
        cv2.circle(img, T(L / 2, W / 2), int(9.15 * ppm), LINE, 1, cv2.LINE_AA)
        for g in (0.0, L):
            s = 1 if g == 0 else -1
            cv2.rectangle(img, T(g, W / 2 - 20.16), T(g + s * 16.5, W / 2 + 20.16), LINE, 1, cv2.LINE_AA)
            cv2.rectangle(img, T(g, W / 2 - 9.16), T(g + s * 5.5, W / 2 + 9.16), LINE, 1, cv2.LINE_AA)
            cv2.line(img, T(g, W / 2 - 3.66), T(g, W / 2 + 3.66), (0, 230, 255), 3, cv2.LINE_AA)
