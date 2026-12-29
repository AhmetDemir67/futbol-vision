"""
Oyuncu takibi değerlendirmesi (Adım 7) — standart çoklu nesne takibi ölçütleri.

    python -m src.evaluation.eval_player_tracking                 # yan açı
    python -m src.evaluation.eval_player_tracking --camera drone

  MOTA  = 1 - (kaçırılan + yanlış tespit + kimlik değişimi) / GT oyuncu sayısı
          (tespit ve takibin genel başarısı; 1 = kusursuz)
  IDF1  = her GT oyuncusunun tek bir iz ID'siyle ne kadar izlendiği
          (kimlik tutarlılığı; ID'ler karışırsa düşer)
  ID değişimi : bir GT oyuncusunun eşleştiği iz ID'sinin değiştiği an sayısı
Eşleştirme eval_players ile aynı: zemin konumu mesafesi <= GT kutusunun yarısı.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import config
from src.detection.player_detector import TEAM_OTHER, detect_video_players
from src.evaluation.eval_players import gt_anchors
from src.preprocessing.video_source import VideoSource
from src.tracking.player_tracker import track_players


def evaluate_tracks(tracks: pd.DataFrame, gt: pd.DataFrame) -> dict:
    """
    Standart CLEAR-MOT ve IDF1 (Bernardin & Stiefelhagen 2008; Ristani ve ark. 2016):
      - MOTA eşleştirmesinde önceki karenin eşleşmesi hâlâ geçerliyse (mesafe <= eşik) KORUNUR;
        kalanlar Macar algoritmasıyla eşlenir. Böylece birbirine yakın iki oyuncuda eşleşme
        her karede baştan kurulup sahte "kimlik değişimi" sayılmaz.
      - IDF1: her (iz, GT oyuncusu) çifti için "ikisi de görünür ve mesafe <= eşik" kare sayısı;
        izler ile GT oyuncuları arasında bu sayıları en büyükleyen bire-bir eşleme.
    """
    gt = gt.assign(gid=gt.team.astype(str) + "_" + gt.player_id.astype(str))
    tg = dict(tuple(tracks.groupby("frame")))
    fn = fp = idsw = 0
    team_pairs = []
    last_match: dict[str, int] = {}                 # GT oyuncusu -> son eşleştiği iz
    prev: dict[str, int] = {}                       # bir önceki karenin eşleşmeleri
    close_counts: dict[tuple[int, str], int] = {}   # IDF1: (iz, GT) yakın kare sayısı
    for f, g in gt.groupby("frame"):
        t = tg.get(f)
        if t is None or not len(t):
            fn += len(g)
            prev = {}
            continue
        tids, gids = t.player_id.to_numpy().astype(int), g.gid.to_numpy()
        D = np.hypot(t.x.to_numpy()[:, None] - g.ax.to_numpy()[None, :],
                     t.y.to_numpy()[:, None] - g.ay.to_numpy()[None, :])
        ok = D <= g.tol.to_numpy()[None, :]
        for i, j in zip(*np.nonzero(ok)):
            close_counts[(tids[i], gids[j])] = close_counts.get((tids[i], gids[j]), 0) + 1
        # 1) önceki eşleşmeyi koru (hâlâ geçerliyse)
        row = {tid: i for i, tid in enumerate(tids)}
        m, used_i, used_j = [], set(), set()
        for j, gid in enumerate(gids):
            i = row.get(prev.get(gid, -1))
            if i is not None and ok[i, j] and i not in used_i:
                m.append((i, j))
                used_i.add(i)
                used_j.add(j)
        # 2) kalanlar Macar algoritmasıyla
        ri = [i for i in range(len(tids)) if i not in used_i]
        cj = [j for j in range(len(gids)) if j not in used_j]
        if ri and cj:
            sub = D[np.ix_(ri, cj)]
            sok = ok[np.ix_(ri, cj)]
            r, c = linear_sum_assignment(np.where(sok, sub, 1e6))
            m += [(ri[a], cj[b]) for a, b in zip(r, c) if sok[a, b]]
        fn += len(g) - len(m)
        fp += len(t) - len(m)
        prev = {}
        for i, j in m:
            tid, gid = int(tids[i]), gids[j]
            if gid in last_match and last_match[gid] != tid:
                idsw += 1
            last_match[gid] = prev[gid] = tid
            team_pairs.append((int(t.team.iloc[i]), int(g.team.iloc[j])))

    # IDF1: izler ile GT oyuncuları arasında en çok ortak (yakın) kareyi veren bire-bir eşleme
    tids = sorted({k[0] for k in close_counts})
    gids = sorted({k[1] for k in close_counts})
    M = np.zeros((len(tids), len(gids)))
    ti, gi = {t: i for i, t in enumerate(tids)}, {g: i for i, g in enumerate(gids)}
    for (t, g), n in close_counts.items():
        M[ti[t], gi[g]] = n
    r, c = linear_sum_assignment(-M) if M.size else ([], [])
    idtp = M[r, c].sum() if M.size else 0
    n_gt, n_tr = len(gt), len(tracks[tracks.frame.isin(gt.frame.unique())])
    # Takım doğruluğu (izin takımı, "diğer" yanlış sayılır; küme -> GT takım eşlemesi çoğunlukla)
    tp = pd.DataFrame(team_pairs, columns=["pred", "true"])
    direct = (tp.pred == tp.true).mean()
    swapped = ((1 - tp.pred) == tp.true).mean() if len(tp) else 0
    team_acc = max(direct, swapped)
    return {
        "MOTA": 1 - (fn + fp + idsw) / n_gt,
        "IDF1": 2 * idtp / (n_gt + n_tr),
        "ID değişimi": idsw,
        "iz (ID) sayısı": int(tracks.player_id.nunique()),
        "GT oyuncu sayısı": int(gt.gid.nunique()),
        "takım doğruluğu": team_acc,
        "'diğer' (gri) %": float((tp.pred == TEAM_OTHER).mean()) if len(tp) else 0.0,
        "kaçırılan %": fn / n_gt,
        "yanlış tespit %": fp / max(1, n_tr),
    }


def evaluate(video) -> dict:
    source = VideoSource(video)
    tracks = track_players(detect_video_players(source), source.field_model(), source.fps, source.camera)
    return evaluate_tracks(tracks, gt_anchors(source))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", choices=list(config.TEST_VIDEOS), default="wide")
    args = ap.parse_args()
    for k, v in evaluate(config.TEST_VIDEOS[args.camera]).items():
        print(f"{k:18s}: {v:.3f}" if isinstance(v, float) else f"{k:18s}: {v}")


if __name__ == "__main__":
    main()
