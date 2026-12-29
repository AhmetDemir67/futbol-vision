"""
Formasyon (diziliş) tahmini (Adım 10).

    python -m src.analytics.formation                  # yan açı
    python -m src.analytics.formation --camera drone

Yöntem (her FORMATION_WINDOW_SEC'lik pencere, her takım için):
  1. Kaleci hariç oyuncuların saha konumu, TAKIMIN AĞIRLIK MERKEZİNE göre alınır
     (takım ileri-geri kaysa da diziliş aynı kalır) ve hücum yönü hep +x olacak
     şekilde çevrilir. x = derinlik (savunma -> hücum), y = genişlik.
  2. ROL ORTALAMASI: takip kimlikleri kopabildiği için oyuncular numarayla değil
     ROLLE eşlenir. N rol (sahadaki oyuncu sayısı) başlatılır; her karede o karenin
     oyuncuları Macar algoritmasıyla rollere atanır (toplam uzaklık en küçük) ve
     rol konumları atanan noktaların ortalamasıyla güncellenir; birkaç tur tekrarlanır
     (K-means'e benzer ama her rol her karede TAM BİR oyuncu alır).
  3. HATLAR: rollerin derinlikleri 1 boyutta 3 ve 4 kümeye ayrılır (sıralı değerlerde
     en iyi bölünme, dinamik programlama ile). Varsayılan 3 hat (savunma / orta
     saha / hücum); 4 hat ancak iç varyansı çok belirgin (FOUR_LINES_GAIN) azaltıyorsa. Arkadan öne küme büyüklükleri = "4-4-2".
  4. Takım şekli: genişlik ve uzunluk (rol konumlarının kapsadığı alan), savunma
     hattının kendi kalesine uzaklığı.

Küçük sahalar (halı saha, 5-7 kişilik takımlar): saha oyuncusu sayısı kamera ayarı FORMATION_N_OUTFIELD
ile verilir; None ise her pencerede görülen oyuncu sayısından çıkarılır. Metre cinsinden sabitler saha
uzunluğuyla ölçeklenir; 7 ve daha az oyunculu takımda hatlar 2 ya da 3 (ör. 2-2-2, 3-2-1, 3-3).

Doğrulama: aynı pencerelerde GT oyuncu konumlarından aynı yöntemle diziliş çıkarılır;
formasyon dizesi ve rol konumları (Macar eşleşmesiyle) karşılaştırılır.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import config
from src.detection.player_detector import TEAM_OTHER

ROLE_ITERS = 5
MIN_PLAYERS_FRAME = 6          # bundan az oyuncusu görünen kare rol ortalamasına girmez
MAX_DEPTH_FROM_MEDIAN_M = 30.0  # saha oyuncusu takımının ortanca derinliğinden bu kadar uzakta olmaz
KEEPER_GAP_M = 8.0             # en geri rol bir sonrakinden bu kadar gerideyse kaleci
N_ROLES = 10                   # kaleci hariç saha oyuncusu
FOUR_LINES_GAIN = 0.75         # 4 hat, 3 hatta göre iç varyansı en az bu oranda azaltmalı
FRAME_STEP = 5                 # pencere içinde her 5 karede bir (0.2 sn) örnek yeter
THREE_LINES_GAIN = 0.5         # küçük takımda 3 hat, 2 hatta göre iç varyansı en az bu oranda azaltmalı
SMALL_TEAM = 7                 # bu kadar ve daha az saha oyuncusu: hat adayları 2 / 3 (büyük takım: 3 / 4)


def _m(v: float) -> float:
    """105 m'lik sahada belirlenmiş bir metre sabitini bu sahanın uzunluğuna ölçekler (105 m'de aynen)."""
    return v * config.FIELD_LENGTH_M / config.PITCH_DEFAULTS["FIELD_LENGTH_M"]


def _attack_sign(team_x: float, other_x: float) -> int:
    """Kalesi solda olan takım +x yönüne hücum eder. Kalenin yeri: takım ortalaması
    rakibinkinden soldaysa (pencere boyunca) kendi kalesi soldadır."""
    return 1 if team_x <= other_x else -1


def average_roles(frames_xy: list[np.ndarray], n_roles: int = N_ROLES) -> np.ndarray:
    """
    frames_xy: her kare için (k, 2) göreli konumlar. Dönüş: (n_roles, 2) rol konumları.
    Başlangıç: tüm karelerin noktaları havuzlanıp K-means ile n_roles kümeye ayrılır
    (uzakta kaçırılan oyuncular yüzünden hiçbir karede n_roles oyuncu olmasa da çalışır).
    Sonra her kare Macar algoritmasıyla rollere atanır; eksik oyunculu karede bazı
    roller o kare güncellenmez.
    """
    from sklearn.cluster import KMeans

    pool = np.concatenate(frames_xy)
    roles = KMeans(n_roles, n_init=5, random_state=0).fit(pool).cluster_centers_
    for _ in range(ROLE_ITERS):
        acc, cnt = np.zeros_like(roles), np.zeros(n_roles)
        for p in frames_xy:
            D = np.linalg.norm(p[:, None] - roles[None], axis=2)
            r, c = linear_sum_assignment(D)
            acc[c] += p[r]
            cnt[c] += 1
        ok = cnt > 0
        roles[ok] = acc[ok] / cnt[ok, None]
    return roles


def team_roles(frames_xy: list[np.ndarray], n_outfield: int | None = N_ROLES) -> np.ndarray:
    """
    Kaleci, kimlik veya forma rengine güvenmeden ayrılır: takım 11 rolle hesaplanır;
    en geri rol bir sonrakinden >= KEEPER_GAP_M geride ise kalecidir, çıkarılır.
    Değilse kaleci görüntüde yok (ya da renkten dolayı başka gruptadır): 10 rol.
    (İlk sürüm tespitteki kaleci işaretini kullanıyordu; forması takımına benzeyen
    kaleci işaretlenmediği için dizilişe "6. defans" olarak giriyordu.)
    n_outfield=None (halı saha): oyuncu sayısı karelerde görülen sayının %90'lık diliminden; o kadar rol
    hesaplanır, en geri rol kaleci boşluğuyla ayrılıyorsa çıkarılır.
    """
    if n_outfield is None:
        n_vis = int(round(np.percentile([len(p) for p in frames_xy], 90)))
        if n_vis >= N_ROLES:
            # büyük saha (10 saha oyuncusu + kaleci görülüyor; sahte izler sayıyı şişirebilir): standart yol.
            # İlk sürüm 11 rolle sınırlıyordu, kaleci boşluğu tutmayınca "4-3-4" gibi 11 kişilik diziliş çıkıyordu.
            return team_roles(frames_xy, N_ROLES)
        n_vis = max(3, n_vis)
        r = average_roles(frames_xy, n_vis)
        d = np.sort(r[:, 0])
        return r[np.argsort(r[:, 0])[1:]] if d[1] - d[0] >= _m(KEEPER_GAP_M) else r
    r11 = average_roles(frames_xy, n_outfield + 1)
    d = np.sort(r11[:, 0])
    if d[1] - d[0] >= _m(KEEPER_GAP_M):
        return r11[np.argsort(r11[:, 0])[1:]]
    return average_roles(frames_xy, n_outfield)


def _best_1d_partition(v: np.ndarray, k: int) -> tuple[list[int], float]:
    """Sıralı değerleri k ardışık gruba bölmenin en küçük iç kareler toplamı (DP)."""
    v = np.sort(v)
    n = len(v)

    def sse(i, j):
        s = v[i:j]
        return float(((s - s.mean()) ** 2).sum())

    INF = float("inf")
    best = [[INF] * (n + 1) for _ in range(k + 1)]
    cut = [[0] * (n + 1) for _ in range(k + 1)]
    best[0][0] = 0.0
    for g in range(1, k + 1):
        for j in range(g, n + 1):
            for i in range(g - 1, j):
                c = best[g - 1][i] + sse(i, j)
                if c < best[g][j]:
                    best[g][j], cut[g][j] = c, i
    sizes, j = [], n
    for g in range(k, 0, -1):
        i = cut[g][j]
        sizes.append(j - i)
        j = i
    return sizes[::-1], best[k][n]


def lines_of(roles: np.ndarray) -> tuple[str, list[int]]:
    """Rollerin derinliğinden hatlar: arkadan öne oyuncu sayıları, örn. '4-4-2' (küçük takımda '2-2-2', '3-3')."""
    depth = roles[:, 0]
    if len(depth) <= SMALL_TEAM:
        s2, e2 = _best_1d_partition(depth, 2)
        if len(depth) < 3:
            return "-".join(map(str, s2)), s2
        s3, e3 = _best_1d_partition(depth, 3)
        sizes = s3 if e3 < (1 - THREE_LINES_GAIN) * e2 else s2
        return "-".join(map(str, sizes)), sizes
    s3, e3 = _best_1d_partition(depth, 3)
    s4, e4 = _best_1d_partition(depth, 4)
    sizes = s4 if e4 < (1 - FOUR_LINES_GAIN) * e3 and min(s4) >= 1 else s3
    return "-".join(map(str, sizes)), sizes


def team_windows(pos: pd.DataFrame, fps: float, id_col: str, keeper_ids: set,
                 window_sec: float = config.FORMATION_WINDOW_SEC, n_outfield: int | None = N_ROLES) -> pd.DataFrame:
    """
    pos: frame, <id_col>, team, field_x, field_y. Her pencere ve takım için diziliş.
    keeper_ids: kaleci iz / oyuncu kimlikleri (dizilişe katılmaz).
    n_outfield: takım başına saha oyuncusu (None: görülen oyuncu sayısından).
    """
    out = []
    win = int(window_sec * fps)
    pos = pos[(pos.team != TEAM_OTHER) & ~pos[id_col].isin(keeper_ids) & pos.field_x.notna()]
    for w0 in range(int(pos.frame.min()), int(pos.frame.max()) + 1, win):
        W = pos[(pos.frame >= w0) & (pos.frame < w0 + win) & (pos.frame % FRAME_STEP == 0)]
        if W.empty:
            continue
        means = W.groupby("team").field_x.mean()
        for team, g in W.groupby("team"):
            other = means.drop(team)
            sign = _attack_sign(means[team], other.iloc[0] if len(other) else config.FIELD_LENGTH_M / 2)
            frames_xy, n_counts = [], []
            # küçük takımda en az oyuncu sayısı da küçülür (10 saha oyuncusunda 6, 6'da 3)
            min_players = MIN_PLAYERS_FRAME if n_outfield is not None and n_outfield >= N_ROLES else \
                max(3, int(round(0.5 * (n_outfield or g.groupby("frame").size().quantile(0.9)))))
            for f, gf in g.groupby("frame"):
                p = gf[["field_x", "field_y"]].to_numpy(float)
                # takımdan derinlikte çok uzak nokta: yanlış takıma atanmış rakip kaleci
                # (drone'da ölçüldü: takımın 42 m önünde bir "rol") veya kendi kalecisi
                p = p[np.abs(p[:, 0] - np.median(p[:, 0])) <= _m(MAX_DEPTH_FROM_MEDIAN_M)]
                n_counts.append(len(p))
                if len(p) < min_players:
                    continue
                p = p - p.mean(0)
                p[:, 0] *= sign
                frames_xy.append(p)
            if not frames_xy:
                continue
            roles = team_roles(frames_xy, n_outfield)
            form, sizes = lines_of(roles)
            gx = g.field_x.to_numpy()
            own_goal = 0.0 if sign == 1 else config.FIELD_LENGTH_M
            back = np.sort(roles[:, 0])[:sizes[0]].mean()          # en geri hattın göreli derinliği
            out.append({"bas_sn": round(w0 / fps, 1), "bit_sn": round((w0 + win) / fps, 1), "takim": int(team),
                        "dizilis": form, "rol_sayisi": len(roles),
                        "genislik_m": round(float(np.ptp(roles[:, 1])), 1),
                        "uzunluk_m": round(float(np.ptp(roles[:, 0])), 1),
                        "savunma_hatti_m": round(float(abs(np.mean(gx) + sign * back - own_goal)), 1),
                        "roles": roles, "sign": sign, "center": g[["field_x", "field_y"]].mean().to_numpy()})
    return pd.DataFrame(out)


def system_formations(tracks: pd.DataFrame, fps: float, camera=None) -> pd.DataFrame:
    n = camera.get("FORMATION_N_OUTFIELD") if camera is not None else config.FORMATION_N_OUTFIELD
    if n is None and {"team", "frame"} <= set(tracks.columns):
        # Oyuncu sayısı görüntüden: iki takımın kare başına görünen sayısının ORTALAMASI eksi kaleci, iki takıma
        # aynı (futbolda iki takım eşit sayıdadır). Halı saha kamera 1: yeleksiz takım kalecilerle 10, yelekli takım
        # uzakta birleşip örtüldüğü için 4-5 görünüyordu; takım başına ayrı sayınca 7'ye 7 maçta "4-3-3" çıkıyordu.
        seen = tracks[tracks.team.isin((0, 1))]
        if "status" in seen.columns:                     # yalnız gerçekten görülenler (tahmini izler sayıyı şişirir)
            seen = seen[seen.status == "detected"]
        per = seen.groupby(["frame", "team"]).size().unstack(fill_value=0)
        if per.shape[1] == 2 and len(per):
            n = int(np.clip(round(per.median().mean()) - 1, 3, N_ROLES))
    return team_windows(tracks, fps, "player_id", set(), n_outfield=n)


def gt_formations(gt: pd.DataFrame, fps: float) -> pd.DataFrame:
    return team_windows(gt, fps, "gid", set())


def compare(sys_f: pd.DataFrame, gt_f: pd.DataFrame) -> pd.DataFrame:
    """Aynı pencere + eşleşen takım: diziliş dizesi ve rol konum hatası (m)."""
    # takım numarası eşlemesi: rol şekli benzerliği yerine ağırlık merkezi yakınlığı
    rows = []
    for w, gs in sys_f.groupby("bas_sn"):
        gg = gt_f[gt_f.bas_sn == w]
        if len(gs) < 1 or gg.empty:
            continue
        C = np.array([[np.linalg.norm(a.center - b.center) for b in gg.itertuples()] for a in gs.itertuples()])
        r, c = linear_sum_assignment(C)
        for i, j in zip(r, c):
            a, b = gs.iloc[i], gg.iloc[j]
            ra, rb = a.roles, b.roles
            D = np.linalg.norm(ra[:, None] - rb[None], axis=2)
            ri, ci = linear_sum_assignment(D)
            rows.append({"bas_sn": w, "takim": a.takim, "sistem": a.dizilis, "gercek": b.dizilis,
                         "ayni": a.dizilis == b.dizilis, "rol_hatasi_m": round(float(D[ri, ci].mean()), 2),
                         "genislik_s/g": f"{a.genislik_m}/{b.genislik_m}",
                         "savunma_hatti_s/g": f"{a.savunma_hatti_m}/{b.savunma_hatti_m}"})
    return pd.DataFrame(rows)


def save_figure(forms: pd.DataFrame, path, title: str) -> None:
    """Pencere başına iki takımın ortalama rol konumları, sahada (hücum yönü korunarak)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.analytics.heatmap import draw_pitch

    wins = sorted(forms.bas_sn.unique())
    nc = min(3, len(wins))
    nr = -(-len(wins) // nc)
    fig, axes = plt.subplots(nr, nc, figsize=(6.0 * nc, 4.3 * nr), squeeze=False)
    for ax in axes.flat[len(wins):]:
        ax.axis("off")
    colors = {0: "#d9534f", 1: "#337ab7"}
    for ax, w in zip(axes.flat, wins):
        draw_pitch(ax)
        txt = []
        for r in forms[forms.bas_sn == w].itertuples():
            P = r.roles.copy()
            P[:, 0] *= r.sign
            P = P + r.center
            ax.scatter(P[:, 0], P[:, 1], s=60, c=colors.get(r.takim, "gray"), edgecolors="white", zorder=3)
            txt.append(f"T{r.takim}: {r.dizilis}")
        ax.set_title(f"{w:.0f}-{w + config.FORMATION_WINDOW_SEC:.0f} sn   " + "   ".join(txt), fontsize=11)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    from src.analytics.distance_speed import gt_tracks, show
    from src.detection.player_detector import detect_video_players
    from src.preprocessing.video_source import VideoSource
    from src.tracking.player_tracker import track_players

    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", choices=list(config.TEST_VIDEOS), default="wide")
    ap.add_argument("--video", default=None)
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()
    source = VideoSource(args.video or config.TEST_VIDEOS[args.camera])
    fps = source.fps
    tracks = track_players(detect_video_players(source), source.field_model(), fps, source.camera)
    sys_f = system_formations(tracks, fps)
    cols = ["bas_sn", "bit_sn", "takim", "dizilis", "genislik_m", "uzunluk_m", "savunma_hatti_m"]
    print("Diziliş zaman çizelgesi (sistem):")
    print(sys_f[cols].to_string(index=False))

    out = config.OUTPUT_DIR / "stats"
    out.mkdir(parents=True, exist_ok=True)
    stem = source.video.stem
    sys_f[cols].to_csv(out / f"dizilis_{stem}.csv", index=False)
    save_figure(sys_f, out / f"dizilis_{stem}.png", "Ortalama rol konumları (sistem)")

    gt_f = gt_formations(gt_tracks(source), fps)
    save_figure(gt_f, out / f"dizilis_{stem}_GT.png", "Ortalama rol konumları (gerçek konumlardan)")
    cmp = compare(sys_f, gt_f)
    print("\nGerçek konumlarla karşılaştırma:")
    print(cmp.to_string(index=False))
    if len(cmp):
        print(f"Aynı diziliş: {cmp.ayni.mean():.0%}   ortalama rol konum hatası: {cmp.rol_hatasi_m.mean():.2f} m")
    print("Kaydedildi:", out)
    if not args.no_window:
        show(out / f"dizilis_{stem}.png", out / f"dizilis_{stem}_GT.png")


if __name__ == "__main__":
    main()
