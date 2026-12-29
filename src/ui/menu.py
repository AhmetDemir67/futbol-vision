"""
OpenCV penceresi üzerinde sade arayüz:
  - Sağ üstte MENÜ düğmesi: açılır panelde gruplanmış tık kutuları (neyin görüneceği).
  - Altta kontrol çubuğu: oynat / duraklat, süre, olay ve highlight işaretli zaman
    çizelgesi (tıklayınca o ana atlar), "sonraki highlight" düğmesi.
Fare tıklamaları cv2.setMouseCallback ile alınır; Ui.pop_actions() ile ana döngüye iletilir.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
ACCENT = (0, 190, 255)          # turuncu-sarı (BGR)
PANEL_BG = (32, 32, 32)
TEXT = (235, 235, 235)
MUTED = (150, 150, 150)
_ASCII = str.maketrans("ıİşŞğĞüÜöÖçÇ", "iIsSgGuUoOcC")


def _t(s: str) -> str:
    return s.translate(_ASCII)


def _blend_rect(img, p0, p1, color, alpha):
    x0, y0 = max(0, p0[0]), max(0, p0[1])
    x1, y1 = min(img.shape[1], p1[0]), min(img.shape[0], p1[1])
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


# (anahtar, etiket, varsayılan, seçenekler) — seçenekli öğe tıklandıkça sıradakine geçer
MENU = [
    ("Oyuncular", [("kutular", "Kutular", True, None),
                   ("numara", "Numaralar", False, None),
                   ("hiz", "Anlik hiz", False, None),
                   ("mesafe", "Kosulan mesafe", False, None)]),
    ("Top", [("top", "Top ve izi", True, None),
             ("buyutec", "Buyutec (topun yakin goruntusu)", True, None),
             ("gercek", "Gercek konum (yalniz SoccerTrack)", False, None)]),
    ("Saha", [("mini_saha", "Mini saha", True, None),
              ("isi", "Isi haritasi", 0, ["Kapali", "Takim 0", "Takim 1"]),
              ("dizilis", "Dizilis", False, None),
              ("saha_cizgileri", "Saha cizgileri (homografi)", False, None)]),
    ("Mac", [("olay_yazi", "Olay yazisi (GOL!, TAC!)", True, None),
             ("ofsayt", "Ofsayt cizgisi (canli)", False, None),
             ("sahiplik", "Topa sahip olma", False, None),
             ("pas_agi", "Pas agi", 0, ["Kapali", "Takim 0", "Takim 1"]),
             ("sut", "Sut haritasi", False, None),
             ("olay_liste", "Olay listesi", False, None),
             ("highlight", "Highlight seridi", True, None),
             ("en_cok", "En cok kosanlar", False, None),
             ("durum", "Durum satiri (teknik)", False, None)]),
]


@dataclass
class Ui:
    width: int
    height: int
    settings: dict = field(default_factory=dict)
    open: bool = False
    panel_w: int = 330
    bar_h: int = 46
    _hits: list = field(default_factory=list)         # (x0, y0, x1, y1, eylem)
    _actions: list = field(default_factory=list)
    _options: dict = field(default_factory=dict)

    def __post_init__(self):
        for _, items in MENU:
            for key, _, default, opts in items:
                self.settings.setdefault(key, default)
                if opts:
                    self._options[key] = opts

    # --- fare -------------------------------------------------------------
    def on_mouse(self, event, x, y, flags, param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for x0, y0, x1, y1, act in reversed(self._hits):
            if x0 <= x <= x1 and y0 <= y <= y1:
                if act[0] == "seek":                               # çizelgede tıklanan yer
                    frac = (x - x0) / max(1, x1 - x0)
                    self._actions.append(("seek", frac))
                else:
                    self._actions.append(act)
                return

    def add_hit(self, rect, action) -> None:
        """Arayüz dışında çizilen bir düğme için tıklama alanı (ör. VAR kartının Kapat düğmesi)."""
        self._hits.append((*rect, action))

    def pop_actions(self) -> list:
        acts, self._actions = self._actions, []
        out = []
        for a in acts:
            if a[0] == "menu":
                self.open = not self.open
                out.append(("redraw",))
            elif a[0] == "toggle":
                key = a[1]
                if key in self._options:
                    self.settings[key] = (self.settings[key] + 1) % len(self._options[key])
                else:
                    self.settings[key] = not self.settings[key]
                out.append(("redraw",))
            else:
                out.append(a)
        return out

    @property
    def content_right(self) -> int:
        """Menü açıkken sağ kenar (mini saha vb. bunun soluna çizilir)."""
        return self.width - (self.panel_w + 10 if self.open else 0)

    # --- çizim ------------------------------------------------------------
    def draw(self, img, t_sec: float, dur_sec: float, paused: bool, events=None, highlights=None,
             fps: float = 25.0) -> np.ndarray:
        self._hits = []
        self._draw_bar(img, t_sec, dur_sec, paused, events, highlights, fps)
        self._draw_menu(img)
        return img

    def _draw_menu(self, img) -> None:
        W = self.width
        # düğme
        bx0, by0, bx1, by1 = W - 104, 10, W - 10, 44
        _blend_rect(img, (bx0, by0), (bx1, by1), PANEL_BG, 0.85)
        cv2.rectangle(img, (bx0, by0), (bx1, by1), ACCENT if self.open else (90, 90, 90), 1, cv2.LINE_AA)
        if self.open:
            cv2.line(img, (bx0 + 12, by0 + 10), (bx0 + 26, by0 + 24), TEXT, 2, cv2.LINE_AA)
            cv2.line(img, (bx0 + 26, by0 + 10), (bx0 + 12, by0 + 24), TEXT, 2, cv2.LINE_AA)
        else:
            for k in range(3):
                cv2.line(img, (bx0 + 11, by0 + 10 + 7 * k), (bx0 + 27, by0 + 10 + 7 * k), TEXT, 2, cv2.LINE_AA)
        cv2.putText(img, "MENU", (bx0 + 36, by0 + 23), FONT, 0.55, TEXT, 1, cv2.LINE_AA)
        self._hits.append((bx0, by0, bx1, by1, ("menu",)))
        if not self.open:
            return
        # panel
        px0, py0 = W - self.panel_w - 10, 54
        rows = sum(1 + len(items) for _, items in MENU)
        py1 = py0 + 20 + rows * 30 + 10
        _blend_rect(img, (px0, py0), (W - 10, py1), PANEL_BG, 0.88)
        cv2.rectangle(img, (px0, py0), (W - 10, py1), (70, 70, 70), 1, cv2.LINE_AA)
        y = py0 + 30
        for title, items in MENU:
            cv2.putText(img, _t(title).upper(), (px0 + 16, y), FONT, 0.45, MUTED, 1, cv2.LINE_AA)
            y += 30
            for key, label, _, opts in items:
                val = self.settings[key]
                on = bool(val)
                cx, cy = px0 + 18, y - 14
                if opts:                                          # seçenekli: küçük hap
                    txt = f"{_t(label)}: {opts[val]}"
                    cv2.putText(img, txt, (px0 + 48, y), FONT, 0.52, TEXT, 1, cv2.LINE_AA)
                    cv2.circle(img, (cx + 9, cy + 9), 9, ACCENT if on else (110, 110, 110), -1 if on else 1,
                               cv2.LINE_AA)
                else:
                    cv2.rectangle(img, (cx, cy), (cx + 18, cy + 18), ACCENT if on else (130, 130, 130),
                                  -1 if on else 1, cv2.LINE_AA)
                    if on:
                        cv2.line(img, (cx + 4, cy + 9), (cx + 8, cy + 14), (20, 20, 20), 2, cv2.LINE_AA)
                        cv2.line(img, (cx + 8, cy + 14), (cx + 15, cy + 4), (20, 20, 20), 2, cv2.LINE_AA)
                    cv2.putText(img, _t(label), (px0 + 48, y), FONT, 0.52, TEXT if on else MUTED, 1, cv2.LINE_AA)
                self._hits.append((px0, y - 22, W - 10, y + 8, ("toggle", key)))
                y += 30

    def _draw_bar(self, img, t_sec, dur_sec, paused, events, highlights, fps) -> None:
        H, W = self.height, self.width
        y0 = H - self.bar_h
        _blend_rect(img, (0, y0), (W, H), (18, 18, 18), 0.78)
        cy = y0 + self.bar_h // 2
        # oynat / duraklat
        if paused:
            pts = np.array([[22, cy - 10], [22, cy + 10], [38, cy]], np.int32)
            cv2.fillPoly(img, [pts], TEXT, cv2.LINE_AA)
        else:
            cv2.rectangle(img, (21, cy - 10), (26, cy + 10), TEXT, -1)
            cv2.rectangle(img, (32, cy - 10), (37, cy + 10), TEXT, -1)
        self._hits.append((8, y0, 50, H, ("play",)))
        mm = lambda s: f"{int(s // 60):02d}:{int(s % 60):02d}"
        cv2.putText(img, f"{mm(t_sec)} / {mm(dur_sec)}", (58, cy + 6), FONT, 0.55, TEXT, 1, cv2.LINE_AA)
        # sağda: PAS (pas haritası), VAR ve sonraki highlight
        px0 = W - 340
        cv2.rectangle(img, (px0, cy - 13), (px0 + 58, cy + 13), ACCENT, 1, cv2.LINE_AA)
        cv2.putText(img, "PAS", (px0 + 12, cy + 6), FONT, 0.55, ACCENT, 1, cv2.LINE_AA)
        self._hits.append((px0, y0, px0 + 58, H, ("pass",)))
        vx0 = W - 270
        cv2.rectangle(img, (vx0, cy - 13), (vx0 + 58, cy + 13), ACCENT, 1, cv2.LINE_AA)
        cv2.putText(img, "VAR", (vx0 + 12, cy + 6), FONT, 0.55, ACCENT, 1, cv2.LINE_AA)
        self._hits.append((vx0, y0, vx0 + 58, H, ("var",)))
        nx0 = W - 190
        has_h = highlights is not None and len(highlights)
        cv2.putText(img, "Sonraki highlight >", (nx0, cy + 6), FONT, 0.5, ACCENT if has_h else MUTED, 1,
                    cv2.LINE_AA)
        if has_h:
            self._hits.append((nx0 - 6, y0, W - 8, H, ("next",)))
        # zaman çizelgesi
        tx0, tx1 = 190, px0 - 24
        cv2.line(img, (tx0, cy), (tx1, cy), (90, 90, 90), 4, cv2.LINE_AA)
        X = lambda s: int(tx0 + (tx1 - tx0) * min(max(s / max(dur_sec, 1e-6), 0), 1))
        if has_h:
            for r in highlights.itertuples():
                cv2.line(img, (X(r.bas_kare / fps), cy), (X(r.bit_kare / fps), cy), ACCENT, 4, cv2.LINE_AA)
        cv2.line(img, (tx0, cy), (X(t_sec), cy), (240, 240, 240), 2, cv2.LINE_AA)
        if events is not None and len(events):
            colors = {"GOL": (0, 215, 255), "TAÇ": (230, 230, 230), "KORNER": (0, 140, 255), "AUT": (200, 200, 0),
                      "KORNER/AUT": (0, 140, 255)}
            for r in events.itertuples():
                x = X(r.t_sec)
                c = colors.get(r.event, TEXT)
                cv2.line(img, (x, cy - 11), (x, cy + 11), c, 2, cv2.LINE_AA)
                if r.event == "GOL":
                    cv2.putText(img, "GOL", (x - 14, cy - 14), FONT, 0.4, c, 1, cv2.LINE_AA)
        cv2.circle(img, (X(t_sec), cy), 7, (255, 255, 255), -1, cv2.LINE_AA)
        self._hits.append((tx0, y0, tx1, H, ("seek",)))
