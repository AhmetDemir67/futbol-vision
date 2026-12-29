"""
Gol tespiti ve kale çizgisi geçişlerinin sınıflandırılması (Adım 8).

Top kale çizgisini (x = 0 veya 105 m) geçtiğinde, geçiş noktasının y değerine bakılır:
  - iki direk arasında (y, 34 ± 3.66 m içinde)  -> GOL
  - direklerin dışında                          -> KORNER veya AUT
KORNER ile AUT'u ayıran kural: topa son dokunan takım
  - kaleyi savunan takımsa  -> KORNER (hücum eden takım korner atar)
  - hücum eden takımsa      -> AUT    (kale vuruşu)
Son dokunan takım bilinmiyorsa "KORNER/AUT" döndürülür.

Sınırlama: yükseklik bilinmez (tek kamera, zemin homografisi) — üst direğin
üstünden geçen top da direkler arasında görünür; üst direk (2.44 m) kontrolü
yapılamaz. Direk genişliğine küçük bir pay eklenir (top çapı + ölçüm hatası).
"""
from __future__ import annotations

from typing import Optional

import config


def in_goal_net(fx, fy):
    """
    Saha koordinatı kale ağının içinde mi (kale çizgisinin arkası, direkler arası).
    Ağdaki top zeminde durduğu için konumu güvenilirdir: golün en güçlü kanıtı.
    """
    import numpy as np

    fx, fy = np.asarray(fx, float), np.asarray(fy, float)
    half = config.GOAL_WIDTH_M / 2 + config.EVENT_POST_TOLERANCE_M
    behind = ((fx < 0) & (fx > -config.GOAL_NET_DEPTH_M)) | \
             ((fx > config.FIELD_LENGTH_M) & (fx < config.FIELD_LENGTH_M + config.GOAL_NET_DEPTH_M))
    return behind & (np.abs(fy - config.FIELD_WIDTH_M / 2) <= half)


def classify_goal_line_crossing(y_cross: float, last_touch_team: Optional[int],
                                defending_team: Optional[int]) -> tuple[str, str]:
    half = config.GOAL_WIDTH_M / 2 + config.EVENT_POST_TOLERANCE_M
    if abs(y_cross - config.FIELD_WIDTH_M / 2) <= half:
        return "GOL", ""
    if last_touch_team is None or defending_team is None:
        return "KORNER/AUT", "son dokunan bilinmiyor"
    if last_touch_team == defending_team:
        return "KORNER", f"son dokunan savunan takım ({last_touch_team})"
    return "AUT", f"son dokunan hücum eden takım ({last_touch_team})"
