"""
Top aday puanı ağırlıklarının ground-truth ile ayarlanması.

Aşırı uyumu (overfitting) önlemek için video 10 sn'lik bloklara bölünür;
çift bloklar ayarlama (eğitim), tek bloklar test için kullanılır. Ağırlıklar
{0,1,2,3} ızgarasında denenir, eğitim kümesinde top-1 isabeti en yüksek olan
seçilir ve test kümesindeki başarı ayrıca raporlanır.

    python -m src.evaluation.tune_ball_weights --step 5
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np

import config
from src.detection.ball_detector import BallDetector
from src.evaluation.eval_ball_tracking import load_gt
from src.preprocessing.video_source import VideoSource

FEATURES = list(config.BALL_SCORE_WEIGHTS)
BLOCK_FRAMES = 250  # 10 sn


def collect(video, step: int):
    """Görünür kareler için (özellik matrisi, etiket vektörü, blok no) listesi."""
    source = VideoSource(video)
    det = BallDetector.for_source(source)
    gt, occ = load_gt(source)
    data = []
    for idx, frame in source.frames(step=step):
        g = gt.loc[idx]
        if idx in occ or g.oov or np.isnan(g.x):
            continue
        cands = det.detect_candidates(frame, max_candidates=None)
        if not cands:
            continue
        tol = max(10.0, float(max(g.w, g.h)))
        X = np.array([[c.features[f] for f in FEATURES] for c in cands])
        y = np.array([np.hypot(c.x - g.x, c.y - g.y) <= tol for c in cands])
        data.append((X, y, idx // BLOCK_FRAMES))
    return data


def evaluate_weights(data, w: np.ndarray, k: int = config.BALL_MAX_CANDIDATES) -> tuple[float, float]:
    """(top-1 isabet, top-k isabet)"""
    top1 = topk = 0
    for X, y, _ in data:
        order = np.argsort(-(X @ w), kind="stable")
        top1 += bool(y[order[0]])
        topk += bool(y[order[:k]].any())
    n = max(1, len(data))
    return top1 / n, topk / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--camera", choices=list(config.TEST_VIDEOS), default="wide")
    args = ap.parse_args()

    data = collect(config.TEST_VIDEOS[args.camera], args.step)
    train = [d for d in data if d[2] % 2 == 0]
    test = [d for d in data if d[2] % 2 == 1]
    print(f"Görünür kare: {len(data)} (eğitim {len(train)}, test {len(test)})")

    w0 = np.array([config.BALL_SCORE_WEIGHTS[f] for f in FEATURES])
    print("Başlangıç ağırlıkları  -> eğitim top1/topk: %.1f%% / %.1f%%, test: %.1f%% / %.1f%%" %
          (*(100 * np.array(evaluate_weights(train, w0))), *(100 * np.array(evaluate_weights(test, w0)))))

    best, best_w = (-1.0, -1.0), None
    for combo in itertools.product(range(4), repeat=len(FEATURES)):
        if sum(combo) == 0:
            continue
        w = np.array(combo, float)
        r = evaluate_weights(train, w)
        if r > best:
            best, best_w = r, w
    best_w = best_w / best_w.sum()
    te = evaluate_weights(test, best_w)
    print("En iyi ağırlıklar      :", {f: round(float(v), 2) for f, v in zip(FEATURES, best_w)})
    print("Ayarlı ağırlıklar      -> eğitim top1/topk: %.1f%% / %.1f%%, test: %.1f%% / %.1f%%" %
          (100 * best[0], 100 * best[1], 100 * te[0], 100 * te[1]))


if __name__ == "__main__":
    main()
