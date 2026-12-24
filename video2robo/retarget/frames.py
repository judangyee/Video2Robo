# 책상 좌표계 → 로봇 좌표계 변환
#
# 입력: 책상 기준 집는 지점과 손 방향 (schema.py), 책상에서 본 로봇 베이스 위치, tcp_offset (profile.py)
# 출력: 로봇(MuJoCo 월드) 기준 손목 site 위치/방향 → ik.py의 targets
#
# 할 일
# - 축 맞추기: 책상은 x=오른쪽, y=앞 / OpenArm은 x=앞, y=왼쪽 (로봇 x = 책상 y, 로봇 y = -책상 x)
# - 로봇 베이스 위치만큼 이동
# - 사람 손 방향을 로봇 손목 방향에 맞추기 (손목 축 방향은 로봇마다 다름)
# - 집는 지점에서 tcp_offset만큼 물러나 손목 site 위치 구하기
import numpy as np

# 책상 축(x=오른쪽, y=앞) → 로봇 축(x=앞, y=왼쪽)
DESK_TO_ROBOT = np.array([[0, 1, 0],
                          [-1, 0, 0],
                          [0, 0, 1.0]])
# 집게를 손이 뻗는 축으로 180° 뒤집기 (두 손가락 집게는 뒤집어도 같은 모양)
FLIP = np.diag([-1.0, -1.0, 1.0])


def desk_to_robot(position, rotation, desk_origin, hand_in_site, tcp_offset, flip=False):
    """책상 기준 집는 지점/손 방향 → 로봇 기준 손목 site 위치/방향 (ik.py의 targets)

    position (N,3), rotation (N,3,3): schema.py의 한쪽 손
    desk_origin (3,):    로봇 좌표계에서 본 책상 마커 위치 [m]
    hand_in_site (3,3):  손목 site에서 본 로봇 손의 축 (profile.py)
    tcp_offset (3,):     손목 site에서 본 집는 지점 [m] (profile.py)
    """
    hand_rot = DESK_TO_ROBOT @ rotation
    if flip:
        hand_rot = hand_rot @ FLIP
    site_rot = hand_rot @ hand_in_site.T
    tip = position @ DESK_TO_ROBOT.T + desk_origin
    return tip - site_rot @ tcp_offset, site_rot