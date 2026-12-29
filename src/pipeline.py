"""
Ana akış (Adım 13): bir videonun bütün analizini sırayla yapar. Demo (demo.py), rapor
(src/report/report_generator.py) ve komut satırı (main.py) aynı fonksiyonu kullanır; ekranda
görülenle raporda yazan aynı hesaptan gelir.

Doküman bölüm 6'daki akış:
  1. Video + saha modeli (homografi)            -> VideoSource, field_model
  2. Oyuncu tespiti ve takibi (Adım 6-7)        -> detect_video_players, track_players
  3. Top takibi (Adım 4-5)                      -> track_ball
  4. Gol / taç / korner (Adım 8)                -> events_from_track
  5. Mesafe / hız (Adım 9), diziliş (Adım 10)   -> kinematics, player_stats, system_formations
  6. Topa sahip olma, pas, şut                  -> ownership, passes, shots
  7. Canlı ofsayt çizgisi                       -> live_offside
  8. Highlight (Adım 11)                        -> motion_energy (optik akış), score_timeline
İki kameralı kurulumda (aynı maçın drone kaydı varsa) olaylar ve sahiplik drone'dan alınır.
Her adım ilk seferde önbelleğe yazılır; ikinci çalıştırma saniyeler sürer.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import config


def analyze(video, log=print) -> dict:
    """
    Bir videonun tam analizi. Dönüş sözlüğü:
      source, model, tracks (oyuncu izleri), shown (izler + anlık hız / mesafe), kin, stats (oyuncu tablosu),
      ball_track, ball_field (topun saha konumu), forms (dizilişler), events (gol / taç / korner / aut),
      own (kare başına sahip), passes, shots, poss_tracks, display_ids, display_rows, poss_warning,
      minimap_ball (drone'dan top konumu, çift kamerada), offside (kare -> durum), offside_moments,
      highlights
    """
    from src.analytics.distance_speed import kinematics, player_stats
    from src.analytics.formation import system_formations
    from src.analytics.offside_live import live_offside, summarize as offside_moments
    from src.analytics.possession import (defending_goals, frame_teams, ownership, passes as find_passes,
                                          shots as find_shots)
    from src.detection.player_detector import detect_video_players
    from src.events.boundary_detector import airborne_frames, events_from_track, snap_ball_to_net
    from src.highlights.highlight_detector import find_highlights, motion_energy, score_timeline
    from src.preprocessing.video_source import VideoSource
    from src.tracking.ball_tracker import DETECTED, HELD, PREDICTED, ball_candidates_for, track_ball
    from src.tracking.multicam import partner_ball_field, partner_events, partner_possession
    from src.tracking.player_tracker import track_players

    source = video if isinstance(video, VideoSource) else VideoSource(video)
    model, fps, n = source.field_model(), source.fps, source.info.frame_count
    cam = source.camera
    R: dict = {"source": source, "model": model, "ball_validated": bool(cam.get("BALL_VALIDATED"))}

    log("Oyuncular bulunuyor ve takip ediliyor (Adım 6-7; ilk seferde birkaç dakika)...")
    tracks = track_players(detect_video_players(source), model, fps, cam)
    log("Top takip ediliyor (Adım 4-5)...")
    ball_track = track_ball(source, tracks)

    # Adım 9: anlık hız ve o ana kadarki mesafe (yumuşatılmış saha konumundan)
    kin = kinematics(tracks, fps, cam.get("SPEED_SMOOTH_SEC"))
    kin["dist_m"] = kin.groupby("player_id").step_m.cumsum()
    shown = tracks.merge(kin[["frame", "player_id", "speed_kmh", "dist_m"]], on=["frame", "player_id"], how="left")
    R.update(tracks=tracks, kin=kin, stats=player_stats(kin, tracks, fps))
    R["forms"] = system_formations(tracks, fps, cam)                 # Adım 10

    # Adım 8: olaylar
    cands = ball_candidates_for(source)
    air = airborne_frames(ball_track, cands, model, config.EVENT_AIRBORNE_RATIO) if cam.get("EVENT_USE_AIRBORNE") else None
    events = events_from_track(ball_track, model, fps, tracks, min_out_sec=cam.get("EVENT_MIN_OUT_SEC"),
                               airborne=air, candidates=cands, statuses=cam.get("EVENT_TRACK_STATUSES"))
    # Gol zamanı ağ gözcüsüyle düzeltildiyse top işareti de ağdaki topa taşınır
    ball_track = snap_ball_to_net(ball_track, cands, model, events, fps)
    # Çift kamera (varsa): olaylar ve topun saha konumu aynı anı çeken drone'dan
    minimap_ball: dict = {}
    pe = partner_events(source, n)
    if pe is not None:
        events = pe
        minimap_ball = {int(r.frame): (r.fx, r.fy, r.status) for r in partner_ball_field(source, n).itertuples()}
    R.update(ball_track=ball_track, events=events, minimap_ball=minimap_ball)

    known = ball_track[ball_track.status.isin([DETECTED, PREDICTED, HELD])]
    Fb = model.to_field(known[["x", "y"]].to_numpy())
    ball_field = pd.DataFrame({"frame": known.frame.to_numpy(), "fx": Fb[:, 0], "fy": Fb[:, 1],
                               "status": known.status.to_numpy()})
    if minimap_ball:
        ball_field = pd.DataFrame([(f, x, y, st) for f, (x, y, st) in minimap_ball.items()],
                                  columns=["frame", "fx", "fy", "status"])
    R["ball_field"] = ball_field

    # Topa sahip olma, pas, şut. Çift kamera: drone'dan, bu kameranın oyuncu numaralarıyla
    log("Topa sahip olma, paslar, şutlar...")
    pp = partner_possession(source, tracks, n)
    R.update(display_ids={}, display_rows=None, poss_warning=None)
    if pp is not None:
        R.update(own=pp["own"], passes=pp["passes"], shots=pp["shots"], poss_tracks=pp["tracks"],
                 display_ids=pp["display_ids"], display_rows=pp["display_rows"])
        shown = shown.merge(pp["display_rows"], on=["frame", "player_id"], how="left")
    else:
        if not cam.get("POSSESSION_STANDALONE_OK"):
            R["poss_warning"] = "tek yan kamera: pas / sut guvenilir degil"
        ft = frame_teams(tracks, fps)
        own = ownership(ft, ball_field, fps)
        R.update(own=own, passes=find_passes(own, ft, fps), shots=find_shots(own, fps, defending_goals(ft)),
                 poss_tracks=ft)
    R["shown"] = shown

    # Canlı ofsayt çizgisi
    R["offside"] = live_offside(tracks, ball_field, fps, cam.get("VAR_PLAYER_SIGMA_M"))
    R["offside_moments"] = offside_moments(R["offside"], fps)

    # Adım 11: highlight'lar (ilk seferde optik akış birkaç dakika sürer, sonra önbellekten)
    log("Öne çıkan anlar hesaplanıyor (ilk seferde optik akış birkaç dakika sürer)...")
    tl = score_timeline(n, fps, motion_energy(source), ball_field, events)
    R["highlights"] = find_highlights(tl, fps)
    return R


def possession_share(own: pd.DataFrame) -> dict[int, float]:
    """Takım -> topa sahip olma payı (ölü top kareleri hariç)."""
    s = own[(own.team >= 0) & ~own.dead].team.value_counts(normalize=True)
    return {int(t): float(v) for t, v in s.items()}


def summary_lines(R: dict) -> list[str]:
    """Komut satırı / demo için kısa özet."""
    fps = R["source"].fps
    ev, sh, ps = R["events"], R["shots"], R["passes"]
    lines = ["Dizilişler: " + ", ".join(f"{r.bas_sn:.0f}s T{r.takim} {r.dizilis}" for r in R["forms"].itertuples())]
    if not R.get("ball_validated", True):
        hl = R["highlights"]
        lines.append("Olaylar, şutlar, topa sahip olma, paslar: bu video için top takibi DOĞRULANMADI, gösterilmiyor "
                     "(etiketle ölçmek için: python -m src.ui.label_tool --mod top / olay)")
        lines.append("Öne çıkan anlar: " + (", ".join(f"{r.bas_sn:.0f}-{r.bit_sn:.0f}s" for r in hl.itertuples())
                                            if len(hl) else "yok"))
        return lines
    lines.append("Olaylar: " + (", ".join(f"{r.t_sec:.1f}s {r.event}" for r in ev.itertuples()) if len(ev) else "yok"))
    lines.append(f"Şutlar: {len(sh)}" + ("  (" + ", ".join(f"{r.t_sec:.1f}s T{r.team}" for r in sh.itertuples()) + ")"
                                         if len(sh) else ""))
    share = possession_share(R["own"])
    lines.append("Topa sahip olma: " + "  ".join(f"T{t} %{100 * v:.0f}" for t, v in sorted(share.items())) +
                 "   paslar (başarılı/toplam): " +
                 "  ".join(f"T{t} {int(g.basarili.sum())}/{len(g)}" for t, g in ps.groupby("team")))
    hl = R["highlights"]
    lines.append("Öne çıkan anlar: " + (", ".join(f"{r.bas_sn:.0f}-{r.bit_sn:.0f}s" for r in hl.itertuples())
                                        if len(hl) else "yok"))
    if R.get("poss_warning"):
        lines.append("Uyarı: " + R["poss_warning"])
    return lines


def run(video, out_dir: Path | None = None, report: bool = True, log=print) -> dict:
    """Tek komutla uçtan uca: analiz + özet + (isteğe bağlı) HTML rapor."""
    R = analyze(video, log)
    for line in summary_lines(R):
        log(line)
    if report:
        from src.report.report_generator import write_report
        R["report_path"] = write_report(R, out_dir or config.OUTPUT_DIR)
        log(f"Rapor: {R['report_path']}")
    return R
