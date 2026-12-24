# 테스트를 위한 가짜 데이터 파일
import numpy as np
from video2robo.schema import Episode, HandTrack

HAND_DOWN = np.diag([1.0, -1.0, -1.0])  # 손끝이 책상을 향하는 방향 (축 정의는 schema.py)


def make_fake_episode(duration: float = 5.0, fps: float = 30.0) -> Episode:
    """왼손은 고정(Stabilizer), 오른손은 원을 그리다가 절반 지점에서 집는 가짜 데이터."""
    t = np.arange(0, duration, 1 / fps)
    n = len(t)
    w = 2 * np.pi / duration
    hands = HandTrack(
        left_position=np.tile([-0.15, 0.35, 0.10], (n, 1)),
        right_position=np.stack([0.15 + 0.05 * np.cos(w * t),
                                 0.35 + 0.05 * np.sin(w * t),
                                 np.full(n, 0.10)], axis=1),
        left_rotation=np.tile(HAND_DOWN, (n, 1, 1)),
        right_rotation=np.tile(HAND_DOWN, (n, 1, 1)),
        left_pinch_dist=np.full(n, 0.06),
        right_pinch_dist=np.where(t > duration / 2, 0.01, 0.06),
        confidence=np.ones(n),
    )
    return Episode(t=t, hands=hands, fps=fps, video_path="mock")
