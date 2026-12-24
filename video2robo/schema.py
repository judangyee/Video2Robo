"""비전 → 계산으로 넘기는 데이터 형식. 항상 양손을 함께 다룬다.

단위: 미터(m), 초(s)

좌표계: 책상 마커 중심이 원점, x=오른쪽, y=앞(사람에서 멀어지는 쪽), z=위
회전: 3x3 회전행렬. 각 열이 책상 좌표계에서 본 손의 축
    z = 손목 → 중지 뿌리 (손이 뻗는 방향)
    x = 새끼 뿌리 → 검지 뿌리 (z에 수직이 되게 보정)
    y = z × x (손바닥에 수직, 대략 집게가 벌어지는 방향)
감지 실패 프레임: 값은 NaN, confidence=0 (한 손이라도 놓치면 실패)
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class HandTrack:
    """양손의 움직임."""
    left_position: np.ndarray     # (N, 3) 왼손 집는 지점 = 엄지 끝과 검지 끝의 중간 [m]
    right_position: np.ndarray    # (N, 3) 오른손 집는 지점 [m]
    left_rotation: np.ndarray     # (N, 3, 3) 왼손 방향
    right_rotation: np.ndarray    # (N, 3, 3) 오른손 방향
    left_pinch_dist: np.ndarray   # (N,) 왼손 엄지-검지 끝 거리 [m]
    right_pinch_dist: np.ndarray  # (N,) 오른손 엄지-검지 끝 거리 [m]
    confidence: np.ndarray        # (N,) 0~1, 두 손 중 낮은 값


@dataclass
class Episode:
    t: np.ndarray           # (N,) 시간 [s]
    hands: HandTrack        # 양손
    fps: float
    video_path: str
