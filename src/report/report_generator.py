"""
Rapor üretimi (Adım 12).

Bir videonun bütün analiz çıktılarını (src/pipeline.analyze) TEK bir HTML dosyasında toplar. Görseller
dosyanın içine gömülür (base64 PNG / JPEG): dosya tek başına taşınabilir, tarayıcıda "Yazdır -> PDF olarak
kaydet" ile PDF'e çevrilebilir. İçerik (doküman 5.12 + ek analizler):
  1. Özet: skor, topa sahip olma, pas, şut
  2. Olay zaman çizelgesi (gol, taç, korner, aut) + zaman şeridi
  3. Oyuncu istatistikleri (mesafe, hız, sprint)
  4. Isı haritaları (takım ve oyuncu)
  5. Dizilişler (zaman pencereleri)
  6. Pas ağı ve şut haritası
  7. Öne çıkan anlar (zaman + küçük görsel)
  8. Potansiyel ofsayt anları
  9. Yöntem ve bilinen sınırlamalar

    python main.py --video data/raw_videos/test_2min_D_20220220_1_0000_0120.mp4
"""
from __future__ import annotations

import base64
import datetime as dt
import html
import io
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402

TEAM_HEX = {0: "#d9534f", 1: "#337ab7"}          # demodaki renklerle aynı (kırmızı / mavi)
TEAM_NAMES = {0: "Takım 0 (kırmızı)", 1: "Takım 1 (mavi)"}


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def _fig_to_img(fig, alt: str) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def _frame_to_img(bgr: np.ndarray, alt: str, width: int = 480) -> str:
    h = int(bgr.shape[0] * width / bgr.shape[1])
    ok, jpg = cv2.imencode(".jpg", cv2.resize(bgr, (width, h)), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return f'<img alt="{html.escape(alt)}" src="data:image/jpeg;base64,{base64.b64encode(jpg.tobytes()).decode()}">'


def _mmss(sec: float) -> str:
    return f"{int(sec // 60)}:{sec % 60:04.1f}"


def _table(df: pd.DataFrame, headers: dict[str, str]) -> str:
    """df'in yalnız headers'taki sütunları, Türkçe başlıklarla."""
    if df is None or not len(df):
        return '<p class="empty">Kayıt yok.</p>'
    cols = [c for c in headers if c in df.columns]
    head = "".join(f"<th>{html.escape(headers[c])}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(r[c]))}</td>" for c in cols) + "</tr>"
                   for _, r in df.iterrows())
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _team_label(t) -> str:
    return TEAM_NAMES.get(int(t), "diğer") if pd.notna(t) and int(t) >= 0 else "—"


# ---------------------------------------------------------------------------
# Hesaplar
# ---------------------------------------------------------------------------
def score(R: dict) -> dict[int, int]:
    """Gol olaylarından skor: golün atıldığı kaleyi savunan takım yemiş sayılır."""
    from src.analytics.possession import defending_goals
    from src.events.boundary_detector import GOAL

    goals = R["events"][R["events"].event == GOAL] if len(R["events"]) else R["events"]
    sides = defending_goals(R.get("poss_tracks", R["tracks"]))       # takım -> savunduğu kalenin x'i
    out = {0: 0, 1: 0}
    for g in goals.itertuples():
        goal_x = 0.0 if g.x < config.FIELD_LENGTH_M / 2 else config.FIELD_LENGTH_M
        conceding = [t for t, gx in sides.items() if gx == goal_x]
        if conceding and conceding[0] in (0, 1):
            out[1 - conceding[0]] += 1
    return out


def shown_numbers(R: dict) -> pd.Series:
    """Çift kamerada ekranda yazan numara (iz başına en sık görülen); yoksa izin kendi numarası."""
    rows = R.get("display_rows")
    if rows is None or not len(rows):
        return pd.Series(dtype=float)
    r = rows.dropna(subset=["show_id"])
    return r.groupby("player_id").show_id.agg(lambda s: int(s.mode().iat[0]))


# ---------------------------------------------------------------------------
# Görseller
# ---------------------------------------------------------------------------
def fig_timeline(R: dict) -> str:
    """Zaman şeridi: olaylar, şutlar, öne çıkan anlar ve topa sahip olan takım."""
    fps = R["source"].fps
    dur = R["source"].info.frame_count / fps
    fig, ax = plt.subplots(figsize=(11, 2.2))
    own = R["own"]
    for t in (0, 1):
        f = own.frame[(own.team == t) & ~own.dead].to_numpy() / fps
        ax.scatter(f, np.full(len(f), 0.08 if t == 0 else -0.08), s=6, c=TEAM_HEX[t], marker="|")
    for r in R["highlights"].itertuples():
        ax.axvspan(r.bas_sn, r.bit_sn, ymin=0.55, ymax=0.95, color="#f0ad4e", alpha=0.35)
    for r in R["events"].itertuples():
        ax.axvline(r.t_sec, color="black", lw=1, ymin=0.15, ymax=0.85)
        ax.text(r.t_sec, 0.62, r.event, rotation=90, fontsize=7, va="bottom", ha="right")
    for r in R["shots"].itertuples():
        ax.scatter([r.t_sec], [0.35], marker="*", s=90, c=TEAM_HEX.get(int(r.team), "gray"), edgecolors="black",
                   zorder=3)
    ax.set_xlim(0, dur)
    ax.set_ylim(-0.3, 1.0)
    ax.set_yticks([0.0, 0.35, 0.75], ["sahiplik", "şut", "olay / öne çıkan"], fontsize=8)
    ax.set_xlabel("saniye")
    ax.grid(axis="x", alpha=0.3)
    return _fig_to_img(fig, "zaman şeridi")


def fig_team_heatmaps(R: dict) -> str:
    from src.analytics.heatmap import TEAM_CMAPS, draw_heatmap, team_maps

    maps = team_maps(R["tracks"])
    if not maps:
        return '<p class="empty">Isı haritası için yeterli veri yok.</p>'
    fig, axes = plt.subplots(1, len(maps), figsize=(6 * len(maps), 4.2))
    for ax, (t, H) in zip(np.atleast_1d(axes), sorted(maps.items())):
        draw_heatmap(ax, H, TEAM_CMAPS.get(t, "Greens"), TEAM_NAMES.get(t, f"Takım {t}"))
    return _fig_to_img(fig, "takım ısı haritaları")


def fig_player_heatmaps(R: dict, nums: pd.Series, per_team: int = 5) -> str:
    from src.analytics.heatmap import TEAM_CMAPS, draw_heatmap, occupancy

    st, tr = R["stats"], R["tracks"]
    rows = [st[st.takim == t].nlargest(per_team, "sure_sn") for t in (0, 1)]
    n = max((len(r) for r in rows), default=0)
    if n == 0:
        return ""
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 5.0), squeeze=False)
    for r_i, sel in enumerate(rows):
        for c_i in range(n):
            ax = axes[r_i, c_i]
            if c_i >= len(sel):
                ax.axis("off")
                continue
            p = sel.iloc[c_i]
            g = tr[tr.player_id == p.player_id]
            H = occupancy(g.field_x.to_numpy(), g.field_y.to_numpy())
            no = int(nums.get(p.player_id, p.player_id))
            draw_heatmap(ax, H, TEAM_CMAPS[r_i], f"#{no}  {p.mesafe_m:.0f} m")
    return _fig_to_img(fig, "oyuncu ısı haritaları")


def fig_formations(R: dict) -> str:
    from src.analytics.heatmap import draw_pitch

    forms = R["forms"]
    if not len(forms):
        return '<p class="empty">Diziliş için yeterli oyuncu görülmedi.</p>'
    wins = sorted(forms.bas_sn.unique())
    nc = min(3, len(wins))
    nr = -(-len(wins) // nc)
    fig, axes = plt.subplots(nr, nc, figsize=(5.2 * nc, 3.8 * nr), squeeze=False)
    for ax in axes.flat[len(wins):]:
        ax.axis("off")
    for ax, w in zip(axes.flat, wins):
        draw_pitch(ax)
        txt = []
        for r in forms[forms.bas_sn == w].itertuples():
            P = r.roles.copy()
            P[:, 0] *= r.sign
            P = P + r.center
            ax.scatter(P[:, 0], P[:, 1], s=55, c=TEAM_HEX.get(r.takim, "gray"), edgecolors="white", zorder=3)
            txt.append(f"T{r.takim} {r.dizilis}")
        end = min(w + config.FORMATION_WINDOW_SEC, R["source"].info.frame_count / R["source"].fps)
        ax.set_title(f"{w:.0f}-{end:.0f} sn: " + ", ".join(txt), fontsize=9)
    return _fig_to_img(fig, "dizilişler")


def fig_pass_networks(R: dict) -> str:
    from src.analytics.heatmap import draw_pitch
    from src.analytics.possession import pass_network

    ps, own, tr = R["passes"], R["own"], R["poss_tracks"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, t in zip(axes, (0, 1)):
        draw_pitch(ax)
        nodes, edges = pass_network(ps, own, tr, t)
        pos = nodes.set_index("player_id")
        for e in edges.itertuples():
            if e.a in pos.index and e.b in pos.index:
                a, b = pos.loc[e.a], pos.loc[e.b]
                ax.plot([a.x, b.x], [a.y, b.y], color=TEAM_HEX[t], lw=0.8 + 1.4 * e.n, alpha=0.75, zorder=2)
        ax.scatter(nodes.x, nodes.y, s=40 + 25 * nodes.n, c=TEAM_HEX[t], edgecolors="white", zorder=3)
        for r in nodes.itertuples():
            ax.text(r.x, r.y, str(int(r.player_id)), color="white", fontsize=7, ha="center", va="center", zorder=4)
        ok = ps[(ps.team == t)]
        ax.set_title(f"{TEAM_NAMES[t]} — başarılı pas {int(ok.basarili.sum())} / {len(ok)}", fontsize=9)
    return _fig_to_img(fig, "pas ağları")


def fig_shot_map(R: dict) -> str:
    from src.analytics.heatmap import draw_pitch

    sh = R["shots"]
    if not len(sh):
        return '<p class="empty">Şut bulunmadı.</p>'
    fig, ax = plt.subplots(figsize=(7, 4.6))
    draw_pitch(ax)
    for r in sh.itertuples():
        c = TEAM_HEX.get(int(r.team), "gray")
        ax.annotate("", xy=(r.bitis_x, r.bitis_y), xytext=(r.x, r.y),
                    arrowprops=dict(arrowstyle="->", color=c, lw=1.6))
        ax.scatter([r.x], [r.y], s=70, c=c, edgecolors="black", zorder=3)
        ax.text(r.x, r.y - 1.8, f"{r.t_sec:.0f}s {r.sonuc}", fontsize=7, color="white", ha="center")
    ax.set_title("Şut haritası (başlangıç -> topun gittiği yer)", fontsize=9)
    return _fig_to_img(fig, "şut haritası")


def highlight_cards(R: dict) -> str:
    src = R["source"]
    hl = R["highlights"]
    if not len(hl):
        return '<p class="empty">Öne çıkan an bulunmadı.</p>'
    bt = R["ball_track"].set_index("frame")
    tr = R["tracks"]
    cards = []
    for r in hl.itertuples():
        f = int(r.zirve_kare)
        img = src.read(f)
        # Topun (yoksa oyuncuların ortalamasının) çevresine yakınlaş: tüm saha karesinde oyuncular seçilmiyor
        x, y = (bt.at[f, "x"], bt.at[f, "y"]) if f in bt.index else (np.nan, np.nan)
        if not np.isfinite(x):
            g = tr[tr.frame == f]
            x, y = (g.x.mean(), g.y.mean()) if len(g) else (np.nan, np.nan)
        k = img.shape[1] / src.info.width                   # konumlar tam çözünürlükte, kare küçültülmüş olabilir
        x, y = (x * k, y * k) if np.isfinite(x) else (img.shape[1] / 2, img.shape[0] / 2)
        w = int(min(img.shape[1], max(480, img.shape[1] / 3)))
        h = int(min(img.shape[0], w * 9 / 16))
        x0 = int(np.clip(x - w / 2, 0, img.shape[1] - w))
        y0 = int(np.clip(y - h / 2, 0, img.shape[0] - h))
        img = img[y0:y0 + h, x0:x0 + w]
        cards.append(f'<figure>{_frame_to_img(img, f"an {r.zirve_sn:.0f} sn")}'
                     f'<figcaption><b>{_mmss(r.bas_sn)} – {_mmss(r.bit_sn)}</b> (puan {r.puan:.1f})<br>'
                     f'{html.escape(str(r.neden))}</figcaption></figure>')
    return '<div class="cards">' + "".join(cards) + "</div>"


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
CSS = """
:root { --ink:#1d2329; --muted:#5d6670; --line:#d9dee3; --bg:#ffffff; --panel:#f5f7f9; --accent:#2e6b34; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 "Segoe UI", system-ui, sans-serif; }
main { max-width:1180px; margin:0 auto; padding:28px 16px 60px; }
h1 { font-size:26px; margin:0 0 4px; } h2 { font-size:19px; margin:36px 0 10px; padding-bottom:6px;
  border-bottom:2px solid var(--accent); }
.meta { color:var(--muted); font-size:13px; }
.warn { background:#fff4e5; border-left:4px solid #f0ad4e; padding:8px 12px; margin:14px 0; }
.kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin-top:18px; }
.kpi { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:12px 14px; }
.kpi .v { font-size:24px; font-weight:600; } .kpi .k { color:var(--muted); font-size:12px; }
table { border-collapse:collapse; width:100%; font-size:13px; margin:8px 0; }
th, td { border-bottom:1px solid var(--line); padding:5px 8px; text-align:left; }
th { background:var(--panel); position:sticky; top:0; }
img { max-width:100%; height:auto; display:block; margin:8px 0; }
.cards { display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:14px; }
figure { margin:0; background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:8px; }
figcaption { font-size:13px; color:var(--ink); }
.empty { color:var(--muted); font-style:italic; }
.t0 { color:#d9534f; font-weight:600; } .t1 { color:#337ab7; font-weight:600; }
@media print { h2 { break-after:avoid; } figure, img, table { break-inside:avoid; } }
"""


def build_html(R: dict) -> str:
    from src.pipeline import possession_share

    src = R["source"]
    fps, n = src.fps, src.info.frame_count
    nums = shown_numbers(R)
    sc = score(R)
    share = possession_share(R["own"])
    ps, sh = R["passes"], R["shots"]

    def kpi(v, k):
        return f'<div class="kpi"><div class="v">{v}</div><div class="k">{html.escape(k)}</div></div>'

    kpis = "".join([
        kpi(f'<span class="t0">{sc[0]}</span> – <span class="t1">{sc[1]}</span>', "Skor (bu kayıtta)"),
        kpi(f'<span class="t0">%{100 * share.get(0, 0):.0f}</span> / <span class="t1">%{100 * share.get(1, 0):.0f}</span>',
            "Topa sahip olma"),
        kpi(" / ".join(f'<span class="t{t}">{int(ps[ps.team == t].basarili.sum())}/{int((ps.team == t).sum())}</span>'
                       for t in (0, 1)), "Başarılı / toplam pas"),
        kpi(" / ".join(f'<span class="t{t}">{int((sh.team == t).sum())}</span>' for t in (0, 1)), "Şut"),
        kpi(f"{len(R['events'])}", "Olay (gol, taç, korner, aut)"),
        kpi(f"{len(R['highlights'])}", "Öne çıkan an"),
    ])

    ev = R["events"].copy()
    if len(ev):
        ev["zaman"] = ev.t_sec.map(_mmss)
        ev["yer"] = [f"x {r.x:.0f} m, y {r.y:.0f} m" for r in ev.itertuples()]
    shots = sh.copy()
    if len(shots):
        shots["zaman"] = shots.t_sec.map(_mmss)
        shots["takım"] = shots.team.map(_team_label)
        shots["oyuncu"] = [int(nums.get(p, p)) if p >= 0 else "?" for p in shots.oyuncu]
        shots["hız"] = shots.hiz_mps.map(lambda v: f"{v:.0f} m/sn")
        shots["mesafe"] = shots.mesafe_m.map(lambda v: f"{v:.0f} m")
    stats = R["stats"][R["stats"].takim.isin((0, 1))].copy()     # hakem / yan hakem ("diğer") tabloda yok
    if len(stats):
        if len(nums):
            stats["numara"] = [int(nums.get(p, p)) for p in stats.player_id]
        else:
            stats["numara"] = stats.player_id
        stats["takım"] = stats.takim.map(_team_label)
        stats["rol"] = np.where(stats.kaleci, "kaleci", "")
    forms = R["forms"]
    ft = forms.assign(takım=forms.takim.map(_team_label)) if len(forms) else forms
    om = R["offside_moments"]

    warn = f'<div class="warn">Uyarı: {html.escape(R["poss_warning"])}</div>' if R.get("poss_warning") else ""
    valid = R.get("ball_validated", True)
    if not valid:
        warn += ('<div class="warn">Bu kayıt için rapor oyuncu, takım, koşu mesafesi, hız, ısı haritası ve diziliş '
                 'sonuçlarını içerir. Topa bağlı bölümler (olaylar, topa sahip olma, pas, şut, ofsayt) bu kamera '
                 'açısı için raporda yer almaz.</div>')
        from src.events.labeled import labeled_goals
        lg = labeled_goals(src.video.stem)
        kpis = "".join([kpi(f"{len(lg)}" if lg else "—", "Gol (elle etiketlenmiş)"), kpi("—", "Topa sahip olma"),
                        kpi(f"{len(stats)}", "Oyuncu izi (tabloda)"), kpi(f"{len(R['highlights'])}", "Öne çıkan an")])
    nv = '<p class="meta">Bu kamera açısı için bu bölüm raporda yer almıyor.</p>'
    nv_ev = nv
    if not valid:
        from src.events.labeled import labeled_goals
        lg = labeled_goals(src.video.stem)
        if lg:
            rows = "".join(f"<tr><td>{_mmss(t)}</td><td>GOL</td><td>elle etiketlenmiş</td></tr>" for t in lg)
            nv_ev = ('<p class="meta">Elle etiketlenmiş olaylar (videoyu izleyerek işaretlendi):</p>'
                     f'<table><tr><th>Zaman</th><th>Olay</th><th>Kaynak</th></tr>{rows}</table>')
    dl_note = (" Bu kayıtta oyuncu kutuları hazır YOLO11 modelinden, top adayları ince ayarlı YOLO11m modelinden "
               "gelir; takip, takım ayrımı ve istatistikler klasiktir.") if src.camera.get("PLAYER_DETECTOR") == "yolo" \
        else " Bu kayıtta derin öğrenme kullanılmaz."
    partner = '<div class="warn">Bu kamera için aynı maçın drone kaydı bulundu: olaylar, sahiplik, pas ve ' \
              'şutlar drone kaydından alındı; oyuncu numaraları drone numaralarıdır.</div>' \
        if R.get("display_ids") else ""

    return f"""<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FutbolAI Maç Raporu</title><style>{CSS}</style></head><body><main>
<h1>FutbolAI Maç Raporu</h1>
<div class="meta">Video: {html.escape(src.video.name)} · Kamera: {html.escape(src.camera.title)} ·
Süre: {_mmss(n / fps)} ({n} kare, {fps:.0f} fps) · Üretildi: {dt.datetime.now():%Y-%m-%d %H:%M}</div>
{warn}{partner}
<div class="kpis">{kpis}</div>

<h2>1. Olay zaman çizelgesi</h2>
{(fig_timeline(R) + _table(ev, {"zaman": "Zaman", "event": "Olay", "yer": "Yer", "detail": "Ayrıntı"})) if valid else nv_ev}

<h2>2. Oyuncu istatistikleri</h2>
<p class="meta">Mesafe ve hız yumuşatılmış saha konumundan; sprint = 1 sn ortalama hız ≥ {config.SPRINT_KMH:.0f} km/s.
Kısa (≤ {config.STATS_MIN_TRACK_SEC:.0f} sn) izler tabloda yok.</p>
{_table(stats, {"numara": "No", "takım": "Takım", "rol": "Rol", "sure_sn": "Süre (sn)", "mesafe_m": "Mesafe (m)",
                "m_dk": "m/dk", "ort_hiz_kmh": "Ort. hız (km/s)", "max_hiz_kmh": "En yüksek (km/s)",
                "sprint": "Sprint", "sprint_m": "Sprint mesafesi (m)"})}

<h2>3. Isı haritaları</h2>
{fig_team_heatmaps(R)}
<p class="meta">En uzun izlenen oyuncular:</p>
{fig_player_heatmaps(R, nums)}

<h2>4. Dizilişler</h2>
{fig_formations(R)}
{_table(ft, {"bas_sn": "Başlangıç (sn)", "bit_sn": "Bitiş (sn)", "takım": "Takım", "dizilis": "Diziliş",
             "genislik_m": "Genişlik (m)", "uzunluk_m": "Uzunluk (m)", "savunma_hatti_m": "Savunma hattı (m)"})}

<h2>5. Topa sahip olma, paslar, şutlar</h2>
{(fig_pass_networks(R) + fig_shot_map(R) + _table(shots, {"zaman": "Zaman", "takım": "Takım", "oyuncu": "Oyuncu",
  "hız": "Hız", "mesafe": "Kaleye", "sonuc": "Sonuç"})) if valid else nv}

<h2>6. Öne çıkan anlar</h2>
{highlight_cards(R)}

<h2>7. Potansiyel ofsayt anları</h2>
<p class="meta">Pas anında hücumcu, sondan ikinci savunmacının çizgisini geçmiş görünüyor; ölçüm belirsizliği
içindeyse "kıl payı". Kesin karar için demodaki VAR görünümü kullanılır.</p>
{_table(om, {c: c for c in om.columns} if len(om) else {}) if valid else nv}

<h2>8. Yöntem ve bilinen sınırlamalar</h2>
<ul>
<li>Klasik görüntü işleme: medyan arka plan çıkarma, morfoloji, renk (HSV / Lab) kümeleme, top-hat,
Hough, homografi, Kalman filtresi, Macar algoritması, dinamik programlama, optik akış.{dl_note}</li>
<li>Ölçülen doğruluk (SoccerTrack etiketli klipler, ayrı test seti): oyuncu takibi yan açı MOTA ~.83 / IDF1 ~.79,
drone ~.80 / ~.88; top görünür karelerde yan açı %56-68, drone %80-87.</li>
<li>Yan açıda uzak kenarda 1 piksel ~1 m: oyuncu konumu derinlikte metrelerce kayabilir; tek yan kamera ile
pas / şut güvenilir değildir (drone eşi varsa ondan alınır).</li>
<li>Oyuncular üst üste bindiğinde (kalabalık, korner) kimlikler karışabilir; numaralar forma numarası değil
takip numarasıdır.</li>
<li>Topa sahip olma yüzdesinde ölçülen ~9 puanlık sistematik sapma vardır (nedeni bulunamadı).</li>
</ul>
</main></body></html>"""


def write_report(R: dict, out_dir: Path | str = config.OUTPUT_DIR) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"rapor_{R['source'].video.stem}.html"
    path.write_text(build_html(R), encoding="utf-8")
    return path
