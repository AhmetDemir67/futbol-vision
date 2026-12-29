"""
Elle etiketlenmiş olaylar (halı saha). Sistem çıktısı DEĞİLDİR: kullanıcının videoyu izleyerek yazdığı goller
(data/labels/halisaha_gol_olaylari.csv, halisaha_olay_kontrol.csv). Demo ve rapor bunları sistemin olaylarından ayrı,
"elle etiketlenmiş" diye işaretli gösterir; analizde (takip, olay kuralları, ölçüm ayarı) hiç kullanılmaz.
"""
from __future__ import annotations

import pandas as pd

import config

LABEL_DIR = config.ROOT_DIR / "data" / "labels"


def labeled_goals(video_stem: str) -> list[float]:
    """Videonun elle etiketlenmiş gol saniyeleri (sıralı, tekrarsız)."""
    out: set[float] = set()
    try:
        g = pd.read_csv(LABEL_DIR / "halisaha_gol_olaylari.csv")
        out |= {float(t) for t in g[(g.video == video_stem) & (g.event == "GOL")].t_sec}
        k = pd.read_csv(LABEL_DIR / "halisaha_olay_kontrol.csv")
        short = video_stem.replace("halisaha_", "")
        out |= {float(t) for t in k[(k.video == short) & (k.karar == "GOL")].sn}
    except (FileNotFoundError, KeyError, ValueError, AttributeError):
        return []
    return sorted(out)
