"""비전 → 계산으로 넘기는 데이터 형식.

단위: 미터(m), 초(s)변경

좌표계: 책상 마커 중심이 원점, x=오른쪽, y=앞(사람에서 멀어지는 쪽), z=위
회전: 3x3 회전행렬
감지 실패 프레임: 값은 NaN, confidence=0
"""
from dataclasses import dataclass
import numpy as np

@dataclass
class HandTrack:
    right_position: np.ndarray    # (N, 3) 오른손 손목 위치 [m]
    left_position: np.ndarray   # (N, 3) 왼손 손목위치 [m]
    right_rotation: np.ndarray    # (N, 3, 3) 오른손 손목 방향
    left_rotation: np.ndarray    # (N, 3, 3) 왼손 손목 방향
    right_pinch_dist: np.ndarray  # (N,) 오른손 엄지-검지 끝 거리 [m]
    left_pinch_dist: np.ndarray  # (N,) 왼손 엄지-검지 끝 거리 [m]
    confidence: np.ndarray  # (N,) 0~1

@dataclass
class Episode:
    t: np.ndarray           # (N,) 시간 [s]
    left: HandTrack
    right: HandTrack
    fps: float
    video_path: str