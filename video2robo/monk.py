# 테스트를 위한 가짜 데이터 파일
import numpy as np
from video2robo.schema import Episode, HandTrack


def _track(pos: np.ndarray) -> HandTrack:
    n = len(pos)
    return HandTrack(
        position=pos,
        rotation=np.repeat(np.eye(3)[None], n, axis=0),
        pinch_dist=np.full(n, 0.06),
        confidence=np.ones(n),
    )


def make_fake_episode(duration: float = 5.0, fps: float = 30.0) -> Episode:
    """왼손은 고정(Stabilizer), 오른손은 원을 그리다가 절반 지점에서 집는 가짜 데이터."""
    t = np.arange(0, duration, 1 / fps)
    w = 2 * np.pi / duration
    left = np.tile([-0.15, 0.35, 0.10], (len(t), 1))
    right = np.stack([0.15 + 0.05 * np.cos(w * t),
                      0.35 + 0.05 * np.sin(w * t),
                      np.full_like(t, 0.10)], axis=1)
    ep = Episode(t=t, left=_track(left), right=_track(right),
                 fps=fps, video_path="mock")
    ep.right.pinch_dist = np.where(t > duration / 2, 0.01, 0.06)
    return ep