"""
FutbolAI komut satırı giriş noktası.

Tek komutla uçtan uca analiz (Adım 13): oyuncu ve top takibi, olaylar, istatistikler, ısı haritaları,
dizilişler, sahiplik / pas / şut, öne çıkan anlar -> data/output/rapor_<video>.html

Örnek:
    python main.py                                  # varsayılan test videosu
    python main.py --video data/raw_videos/mac.mp4
    python main.py --rapor-yok                      # yalnız özet (rapor yazma)
    python main.py --acma                           # raporu tarayıcıda otomatik açma
    python main.py --info                           # sadece video bilgisini yazdır
    python main.py --video yeni_mac.mp4             # YENİ video: ilk açılışta saha ölçüsü sorulur ve
                                                    # kalibrasyon penceresi açılır (bir kez), sonra analiz
    python main.py --video yeni_mac.mp4 --uzunluk 40 --genislik 25 --kale 3     # ölçüler komutta
"""
import argparse
from pathlib import Path

import config
from src.preprocessing.frame_utils import get_video_info


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FutbolAI - görüntü tabanlı maç analizi")
    parser.add_argument("--video", type=Path, default=config.DEFAULT_VIDEO,
                        help="Analiz edilecek video dosyası")
    parser.add_argument("--output", type=Path, default=config.OUTPUT_DIR,
                        help="Çıktı klasörü")
    parser.add_argument("--info", action="store_true",
                        help="Sadece video bilgilerini yazdır ve çık")
    parser.add_argument("--rapor-yok", action="store_true",
                        help="HTML rapor yazma, yalnız özeti yazdır")
    parser.add_argument("--acma", action="store_true",
                        help="Bitince raporu tarayıcıda otomatik açma")
    parser.add_argument("--uzunluk", type=float, default=None, help="Yeni video: saha uzunluğu (m)")
    parser.add_argument("--genislik", type=float, default=None, help="Yeni video: saha genişliği (m)")
    parser.add_argument("--kale", type=float, default=None, help="Yeni video: kale genişliği (m)")
    parser.add_argument("--kalibre", action="store_true", help="Kalibrasyonu baştan yap (yeni video için)")
    parser.add_argument("--is", dest="isci", type=int, default=None,
                        help=f"İlk hazırlıkta kaç işlemci çekirdeği kullanılsın (varsayılan {config.N_WORKERS})")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    info = get_video_info(args.video)
    print(f"Video : {args.video}")
    print(f"Boyut : {info.width}x{info.height}  |  FPS: {info.fps:.2f}  |  "
          f"Kare: {info.frame_count}  |  Süre: {info.duration_sec:.1f} sn")

    if args.info:
        return

    # Yeni (SoccerTrack dışı) video ilk kez açılıyorsa: saha ölçüleri + kalibrasyon penceresi, sonra analiz
    if args.isci:
        config.N_WORKERS = args.isci
    from src.preprocessing.manual_calibration import ensure_calibration
    ensure_calibration(args.video, args.uzunluk, args.genislik, args.kale, force=args.kalibre)
    from src.pipeline import run
    R = run(args.video, args.output, report=not args.rapor_yok)
    if R.get("report_path") and not args.acma:
        import webbrowser
        print("Rapor tarayıcıda açılıyor...")
        webbrowser.open(Path(R["report_path"]).resolve().as_uri())


if __name__ == "__main__":
    main()
