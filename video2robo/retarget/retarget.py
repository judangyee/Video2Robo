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
