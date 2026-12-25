# 에피소드 하나를 로봇 궤적으로 변환 (frames → ik를 순서대로 실행)
#
# 입력: Episode (schema.py), RobotProfile (profile.py)
# 출력: 로봇 궤적 — 형식은 export/lerobot.py 맨 위의 robot_traj 참고
#
# 할 일
# - confidence가 낮은 프레임 제외, 손 떨림 줄이기
# - frames.py로 좌표 변환 → ik.py의 solve_trajectory로 관절 각도 계산
# - 엄지-검지 거리 → 그리퍼 0(닫힘)~1(열림)
# - 양팔 IK가 모두 성공한 프레임만 valid=True
"""에피소드 하나 → 로봇 궤적. 출력 형식은 export/lerobot.py의 robot_traj."""
import numpy as np

from video2robo.retarget.frames import desk_to_robot
from video2robo.retarget.ik import IKSolver, solve_trajectory
from video2robo.retarget.profile import SIDES, RobotProfile
from video2robo.schema import Episode

MIN_CONFIDENCE = 0.5
PINCH_CLOSED, PINCH_OPEN = 0.01, 0.06  # 엄지-검지 거리 [m]: 이하면 완전히 닫힘, 이상이면 완전히 열림


def retarget(ep: Episode, robot: RobotProfile, desk_origin, actuator: str, flip: dict | None = None) -> dict:
    """desk_origin: 로봇 좌표계에서 본 책상 마커 위치 [m]
    actuator:    작업하는 팔 "left" 또는 "right"
    flip:        {"left": bool, "right": bool}. None이면 IK가 잘 되는 쪽을 고른다.
                 같은 데이터셋의 다음 에피소드에는 첫 결과의 traj["flip"]을 넘겨 손목 방향을 통일할 것.
    """
    if actuator not in SIDES:
        raise ValueError(f"actuator는 'left' 또는 'right'여야 합니다: {actuator!r}")
    for s in SIDES:
        if not robot.tcp_offset[s].any():
            raise ValueError(f"{robot.name}: {s} 팔의 tcp_offset이 없습니다. 손목에서 집는 지점까지를 YAML에 적어주세요")

    # 1. 양손이 모두 제대로 인식된 프레임 찾기
    hands = ep.hands
    hand = {s: (getattr(hands, f"{s}_position"), getattr(hands, f"{s}_rotation")) for s in SIDES}
    pinch = {s: getattr(hands, f"{s}_pinch_dist") for s in SIDES}
    seen = hands.confidence >= MIN_CONFIDENCE
    for s in SIDES:
        seen = seen & np.isfinite(hand[s][0]).all(axis=1) & np.isfinite(hand[s][1]).all(axis=(1, 2))
        seen = seen & np.isfinite(pinch[s])

    # 2. 집게를 그대로 / 180° 뒤집어서 IK 풀기
    solver = IKSolver(robot.model, robot.arms)
    tried = {}
    for f in (False, True):
        if flip is not None and f not in flip.values():
            continue
        targets = {s: desk_to_robot(*hand[s], desk_origin, robot.hand_in_site[s], robot.tcp_offset[s], f)
                   for s in SIDES}
        tried[f] = solve_trajectory(solver, targets, valid={s: seen for s in SIDES}, q0=robot.q_home)

    # 3. 팔마다 더 잘 되는 쪽 고르기
    if flip is None:
        def score(s, f):  # 성공 프레임이 많은 쪽, 같으면 관절이 덜 움직이는 쪽
            Q, ok = tried[f]
            return ok[s].sum(), -np.abs(np.diff(Q[s][ok[s]], axis=0)).sum()
        flip = {s: max((False, True), key=lambda f: score(s, f)) for s in SIDES}

    return {
        "fps": ep.fps,
        "q": {s: tried[flip[s]][0][s] for s in SIDES},
        "gripper": {s: np.clip((pinch[s] - PINCH_CLOSED) / (PINCH_OPEN - PINCH_CLOSED), 0, 1) for s in SIDES},
        "valid": seen & tried[flip["left"]][1]["left"] & tried[flip["right"]][1]["right"],
        "actuator": np.full(len(ep.t), actuator),
        "flip": flip,
    }