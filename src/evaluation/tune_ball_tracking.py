"""
Çevrimdışı top takibi (dinamik programlama) parametrelerinin ayarlanması.

Video 10 sn'lik bloklara bölünür; çift bloklar ayarlama, tek bloklar test.
Küçük bir ızgara denenir, eğitimde en iyi olan seçilir, test başarısı raporlanır.

    python -m src.evaluation.tune_ball_tracking          # yan açı
    python -m src.evaluation.tune_ball_tracking drone    # drone
"""
from __future__ import annotations

import itertools

import config
from src.detection.ball_detector import detect_video_candidates
from src.evaluation.eval_ball_tracking import load_gt, score_track
from src.preprocessing.video_source import VideoSource
from src.tracking import ball_tracker

BLOCK = 250
GRID = {
    "BALL_DP_SCORE_BIAS": [0.58, 0.62, 0.66, 0.70],
    "BALL_DP_DIST_WEIGHT": [0.0, 0.004, 0.01],
    "BALL_DP_JUMP_PENALTY": [0.5, 1.5, 3.0],
    "BALL_DP_MAX_GAP": [8, 12, 20],
}


def main() -> None:
    import sys
    cam = sys.argv[1] if len(sys.argv) > 1 else "wide"
    source = VideoSource(config.TEST_VIDEOS[cam])
    cands = detect_video_candidates(source)
    gt, occ = load_gt(source)
    train_gt = gt[(gt.index // BLOCK) % 2 == 0]
    test_gt = gt[(gt.index // BLOCK) % 2 == 1]

    def run(params):
        for k, v in params.items():
            setattr(config, k, v)
        tr = ball_tracker.track_ball_offline(cands)
        return score_track(tr, train_gt, occ), score_track(tr, test_gt, occ)

    base = {k: getattr(config, k) for k in GRID}
    b_tr, b_te = run(base)
    print(f"Mevcut {base}\n  eğitim {b_tr['görünür isabet']:.1%}  test {b_te['görünür isabet']:.1%}")

    best = (-1.0, None, None)
    for combo in itertools.product(*GRID.values()):
        params = dict(zip(GRID, combo))
        tr, te = run(params)
        if tr["görünür isabet"] > best[0]:
            best = (tr["görünür isabet"], params, te)
    print(f"En iyi {best[1]}\n  eğitim {best[0]:.1%}  test {best[2]['görünür isabet']:.1%}  "
          f"(örtülü isabet test: {best[2]['örtülü isabet']:.1%})")


if __name__ == "__main__":
    main()
