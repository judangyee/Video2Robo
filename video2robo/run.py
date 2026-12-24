# 전체 과정을 순서대로 실행하는 시작점
#
# 영상 → vision(Episode) → retarget(로봇 궤적) → render(합성 영상) → export(LeRobotDataset)
#
# 입력: data/raw/ 의 촬영 폴더, 로봇 파일(.urdf/.xml/.yaml)
# 출력: data/datasets/ 의 LeRobotDataset (ARD-VLA 학습에 사용)
#
# 촬영 폴더 구조 (원본은 수정하지 않는다. 카메라나 책상을 건드리면 새 세팅 폴더를 만든다)
#   data/raw/<촬영 세팅>/
#     calib.yaml                       카메라 보정값과 위치
#     empty_left.mp4, empty_right.mp4  빈 책상
#     ep_000/
#       left.mp4, right.mp4            작업 영상
#       meta.yaml                      작업 설명, 작업하는 팔(left/right)
#   data/work/                         중간 결과 (지워도 다시 만들 수 있음)
