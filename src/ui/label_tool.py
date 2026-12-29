"""
Elle etiketleme aracı — hazır "doğru cevabı" olmayan videolar (halı saha) için ölçüm etiketleri.

    python -m src.ui.label_tool --video data/yeni_veri/HS_saha_1.mp4 --mod top    --bas 0 --bit 300 --aralik 1
    python -m src.ui.label_tool --video data/yeni_veri/HS_saha_1.mp4 --mod oyuncu --bas 0 --bit 300 --aralik 15
    python -m src.ui.label_tool --video data/yeni_veri/HS_saha_1.mp4 --mod olay   --bas 0 --bit 600

Modlar (etiketler data/labels/<video>_<mod>.csv; her işaretlemede kaydedilir, yeniden açınca kaldığı yerden):
  top    : aralıklı karelerde topa tıkla. o = top görünmüyor (oyuncu arkasında / havada seçilemiyor),
           d = kadraj dışı, s = bu kareyi atla, b = önceki kare, q = kaydet ve çık. Farenin çevresi büyütülür.
  oyuncu : aralıklı karelerde her oyuncunun AYAĞINA tıkla. 1 / 2 = takım (yelek rengine göre),
           3 = diğer (kaleci, hakem); u = son tıklamayı geri al, Enter = sonraki kare, b = önceki, q = çık.
  olay   : videoyu oynat; olay anında tuşa bas: g = GOL, t = TAÇ, k = KORNER, a = AUT; x = son olayı sil.
           boşluk = duraklat / oynat, , . = bir kare geri / ileri (duraklatılmışken), j / l = 5 sn geri / ileri.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.evaluation.eval_labels import load_labels, save_labels

DISP_W = 1400                       # ekran genişliği (px)
TEAM_COLORS = {0: (60, 60, 230), 1: (230, 160, 40), 2: (170, 170, 170)}
EVENT_KEYS = {ord("g"): "GOL", ord("t"): "TAÇ", ord("k"): "KORNER", ord("a"): "AUT"}


def _fit(frame: np.ndarray) -> tuple[np.ndarray, float]:
    ds = min(1.0, DISP_W / frame.shape[1])
    return cv2.resize(frame, None, fx=ds, fy=ds), ds


def _text(img, txt, y=28, color=(255, 255, 255)):
    cv2.putText(img, txt, (10, y), 0, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, txt, (10, y), 0, 0.65, color, 2, cv2.LINE_AA)


def _magnifier(img: np.ndarray, full: np.ndarray, ds: float, mouse, zoom: int = 4, half: int = 30) -> None:
    """Farenin çevresini (tam çözünürlükten) büyütüp sağ üst köşeye çizer: küçük topu tam tıklamak için."""
    if mouse is None:
        return
    fx, fy = int(mouse[0] / ds), int(mouse[1] / ds)
    h, w = full.shape[:2]
    x0, y0 = max(0, fx - half), max(0, fy - half)
    crop = full[y0:min(h, fy + half), x0:min(w, fx + half)]
    if crop.size == 0:
        return
    big = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    c = ((fx - x0) * zoom, (fy - y0) * zoom)
    cv2.drawMarker(big, c, (0, 255, 255), cv2.MARKER_CROSS, 20, 1)
    bh, bw = big.shape[:2]
    if bh < img.shape[0] and bw < img.shape[1]:
        img[0:bh, img.shape[1] - bw:] = big
        cv2.rectangle(img, (img.shape[1] - bw, 0), (img.shape[1] - 1, bh - 1), (0, 255, 255), 1)


def _frames(src, bas: float, bit: float | None, aralik: float) -> list[int]:
    n = src.info.frame_count
    last = n - 1 if bit is None else min(n - 1, int(bit * src.fps))
    return list(range(int(bas * src.fps), last + 1, max(1, int(round(aralik * src.fps)))))


def label_ball(video, bas: float, bit: float | None, aralik: float) -> None:
    from src.preprocessing.video_source import VideoSource

    src = VideoSource(video)
    frames = _frames(src, bas, bit, aralik)
    old = load_labels(video, "top")
    rows = {int(r.frame): r._asdict() for r in old.itertuples(index=False)} if old is not None else {}
    i = next((k for k, f in enumerate(frames) if f not in rows), len(frames) - 1)
    mouse = {"p": None, "click": None}
    win = "Top etiketleme"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, lambda ev, x, y, *_: mouse.update(
        p=(x, y), click=(x, y) if ev == cv2.EVENT_LBUTTONDOWN else mouse["click"]))

    def save():
        if rows:
            save_labels(pd.DataFrame(rows.values())[["frame", "x", "y", "durum"]], video, "top")

    full = None
    cur = None
    while 0 <= i < len(frames):
        f = frames[i]
        if cur != f:
            full, cur = src.read(f, scale=1.0), f
        img, ds = _fit(full)
        r = rows.get(f)
        if r is not None and r["durum"] == "gorunur":
            cv2.circle(img, (int(r["x"] * ds), int(r["y"] * ds)), 9, (0, 255, 0), 2)
        _magnifier(img, full, ds, mouse["p"])
        done = sum(1 for g in frames if g in rows)
        _text(img, f"kare {f} ({f / src.fps:.1f} sn)  {i + 1}/{len(frames)}  etiketli {done}  "
                   f"[{'' if r is None else r['durum']}]")
        _text(img, "topa tikla | o: gorunmuyor  d: kadraj disi  s: atla  b: geri  q: kaydet-cik", 56, (0, 255, 255))
        cv2.imshow(win, img)
        key = cv2.waitKey(20) & 0xFF
        if mouse["click"] is not None:
            x, y = mouse["click"][0] / ds, mouse["click"][1] / ds
            rows[f] = {"frame": f, "x": round(x, 1), "y": round(y, 1), "durum": "gorunur"}
            mouse["click"] = None
            save()
            i += 1
        elif key in (ord("o"), ord("d")):
            rows[f] = {"frame": f, "x": np.nan, "y": np.nan, "durum": "gorunmuyor" if key == ord("o") else "kadraj_disi"}
            save()
            i += 1
        elif key == ord("s"):
            i += 1
        elif key == ord("b"):
            i = max(0, i - 1)
        elif key == ord("q"):
            break
    save()
    cv2.destroyAllWindows()
    print(f"Top etiketleri: {len(rows)} kare -> data/labels/{Path(video).stem}_top.csv")


def label_players(video, bas: float, bit: float | None, aralik: float) -> None:
    from src.preprocessing.video_source import VideoSource

    src = VideoSource(video)
    frames = _frames(src, bas, bit, aralik)
    old = load_labels(video, "oyuncu")
    pts: dict[int, list[tuple[float, float, int]]] = {}
    if old is not None:
        for r in old.itertuples(index=False):
            pts.setdefault(int(r.frame), []).append((r.x, r.y, int(r.takim)))
    i = next((k for k, f in enumerate(frames) if f not in pts), len(frames) - 1)
    state = {"takim": 0, "click": None, "p": None}
    win = "Oyuncu etiketleme"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, lambda ev, x, y, *_: state.update(
        p=(x, y), click=(x, y) if ev == cv2.EVENT_LBUTTONDOWN else state["click"]))

    def save():
        rows = [(f, x, y, t) for f, lst in pts.items() for x, y, t in lst]
        save_labels(pd.DataFrame(rows, columns=["frame", "x", "y", "takim"]), video, "oyuncu")

    full = cur = None
    while 0 <= i < len(frames):
        f = frames[i]
        if cur != f:
            full, cur = src.read(f, scale=1.0), f
        img, ds = _fit(full)
        for x, y, t in pts.get(f, []):
            cv2.circle(img, (int(x * ds), int(y * ds)), 6, TEAM_COLORS[t], -1)
            cv2.circle(img, (int(x * ds), int(y * ds)), 7, (255, 255, 255), 1)
        _magnifier(img, full, ds, state["p"], zoom=3, half=40)
        _text(img, f"kare {f} ({f / src.fps:.1f} sn)  {i + 1}/{len(frames)}  bu karede {len(pts.get(f, []))} oyuncu  "
                   f"secili takim: {state['takim'] + 1 if state['takim'] < 2 else 'diger'}", 28, TEAM_COLORS[state["takim"]])
        _text(img, "AYAGA tikla | 1/2: takim  3: diger  u: geri al  Enter: sonraki  b: onceki  q: kaydet-cik", 56,
              (0, 255, 255))
        cv2.imshow(win, img)
        key = cv2.waitKey(20) & 0xFF
        if state["click"] is not None:
            x, y = state["click"][0] / ds, state["click"][1] / ds
            pts.setdefault(f, []).append((round(x, 1), round(y, 1), state["takim"]))
            state["click"] = None
            save()
        elif key in (ord("1"), ord("2"), ord("3")):
            state["takim"] = key - ord("1")
        elif key == ord("u") and pts.get(f):
            pts[f].pop()
            save()
        elif key in (10, 13):
            pts.setdefault(f, [])
            i += 1
        elif key == ord("b"):
            i = max(0, i - 1)
        elif key == ord("q"):
            break
    save()
    cv2.destroyAllWindows()
    print(f"Oyuncu etiketleri: {sum(len(v) for v in pts.values())} oyuncu, {len(pts)} kare")


def label_events(video, bas: float, bit: float | None) -> None:
    from src.preprocessing.video_source import VideoSource

    src = VideoSource(video)
    fps, n = src.fps, src.info.frame_count
    end = n - 1 if bit is None else min(n - 1, int(bit * fps))
    old = load_labels(video, "olay")
    events = old.to_dict("records") if old is not None else []
    cap = cv2.VideoCapture(str(src.video))
    f = int(bas * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    paused, frame = False, None
    win = "Olay etiketleme"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def save():
        df = pd.DataFrame(events, columns=["frame", "t_sec", "event", "detail"])
        save_labels(df, video, "olay")

    while f <= end:
        if not paused or frame is None:
            ok, frame = cap.read()
            if not ok:
                break
            f = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        img, _ = _fit(frame)
        _text(img, f"{f / fps:.1f} sn  {'DURAKLATILDI' if paused else ''}  olay sayisi {len(events)}")
        _text(img, "g: GOL  t: TAC  k: KORNER  a: AUT  x: son olayi sil | bosluk: dur  , .: kare  j l: 5 sn  q: cik",
              56, (0, 255, 255))
        for k, e in enumerate(events[-5:]):
            _text(img, f"{e['t_sec']:.1f} sn {e['event']}", 90 + 26 * k, (0, 255, 0))
        cv2.imshow(win, img)
        key = cv2.waitKey(1 if not paused else 30) & 0xFF
        if key in EVENT_KEYS:
            events.append({"frame": f, "t_sec": round(f / fps, 2), "event": EVENT_KEYS[key], "detail": ""})
            save()
        elif key == ord("x") and events:
            events.pop()
            save()
        elif key == ord(" "):
            paused = not paused
        elif key in (ord(","), ord("."), ord("j"), ord("l")):
            step = {ord(","): -1, ord("."): 1, ord("j"): -int(5 * fps), ord("l"): int(5 * fps)}[key]
            f = max(0, min(end, f + step))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, frame = cap.read()
        elif key == ord("q"):
            break
    save()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Olay etiketleri: {len(events)} olay")


def main() -> None:
    ap = argparse.ArgumentParser(description="Elle etiketleme (top / oyuncu / olay)")
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--mod", choices=["top", "oyuncu", "olay"], required=True)
    ap.add_argument("--bas", type=float, default=0.0, help="Başlangıç saniyesi")
    ap.add_argument("--bit", type=float, default=None, help="Bitiş saniyesi (yoksa video sonu)")
    ap.add_argument("--aralik", type=float, default=None, help="Kaç saniyede bir kare (top: 1, oyuncu: 15)")
    a = ap.parse_args()
    if a.mod == "top":
        label_ball(a.video, a.bas, a.bit, a.aralik or 1.0)
    elif a.mod == "oyuncu":
        label_players(a.video, a.bas, a.bit, a.aralik or 15.0)
    else:
        label_events(a.video, a.bas, a.bit)


if __name__ == "__main__":
    main()
