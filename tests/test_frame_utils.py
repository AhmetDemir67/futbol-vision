"""frame_utils testleri — sentetik video üzerinde, gerçek veri gerektirmez."""
import cv2
import numpy as np
import pytest

from src.preprocessing.frame_utils import (
    VideoWriter,
    concat_videos,
    extract_frames,
    get_video_info,
    iter_frames,
    normalize_frame,
    read_frame_at,
    resize_frame,
    trim_video,
)

W, H, FPS, N = 160, 90, 25, 50


def _make_video(path, n=N):
    """Her karede parlaklığı kare numarasını kodlayan sentetik video yazar."""
    with VideoWriter(path, fps=FPS) as w:
        for i in range(n):
            w.write(np.full((H, W, 3), i * 4, dtype=np.uint8))
    return path


@pytest.fixture
def video(tmp_path):
    return _make_video(tmp_path / "synthetic.mp4")


def test_video_info(video):
    info = get_video_info(video)
    assert (info.width, info.height, info.frame_count) == (W, H, N)
    assert info.fps == pytest.approx(FPS)
    assert info.duration_sec == pytest.approx(N / FPS)


def test_iter_frames_all(video):
    frames = list(iter_frames(video))
    assert [i for i, _ in frames] == list(range(N))
    assert frames[0][1].shape == (H, W, 3)


def test_iter_frames_step_range_scale(video):
    frames = list(iter_frames(video, step=5, scale=0.5, start_frame=10, end_frame=30))
    assert [i for i, _ in frames] == [10, 15, 20, 25]
    assert frames[0][1].shape == (H // 2, W // 2, 3)
    # Parlaklık kare numarasıyla eşleşmeli (sıkıştırma toleransıyla)
    for idx, f in frames:
        assert abs(float(f.mean()) - idx * 4) < 6


def test_read_frame_at(video):
    f = read_frame_at(video, 20)
    assert abs(float(f.mean()) - 80) < 6
    with pytest.raises(IndexError):
        read_frame_at(video, N + 10)


def test_missing_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        get_video_info(tmp_path / "yok.mp4")


def test_extract_frames(video, tmp_path):
    saved = extract_frames(video, tmp_path / "frames", every_n=10)
    assert len(saved) == 5 and all(p.exists() for p in saved)


def test_resize_and_normalize():
    img = np.random.default_rng(0).integers(0, 255, (100, 200, 3), dtype=np.uint8)
    assert resize_frame(img, 0.5).shape == (50, 100, 3)
    assert resize_frame(img, 1.0) is img
    assert normalize_frame(img).shape == img.shape


def test_trim_and_concat(video, tmp_path):
    # Stream copy keyframe'lere hizalanır; kare sayısını yaklaşık kontrol ediyoruz
    joined = concat_videos([video, video], tmp_path / "joined.mp4")
    assert abs(get_video_info(joined).frame_count - 2 * N) <= 2
    part = trim_video(joined, tmp_path / "part.mp4", start_sec=0, duration_sec=1.0)
    assert get_video_info(part).frame_count > 0
