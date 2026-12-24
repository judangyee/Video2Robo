""" AI로 만든 임시코드
로봇 궤적 → LeRobotDataset.

입력 (retarget.py가 만들 형식):
robot_traj = {
    "fps": 30.0,
    "q":        {"left": (N, 7), "right": (N, 7)},   # 관절 각도 [rad]
    "gripper":  {"left": (N,),   "right": (N,)},     # 0(닫힘) ~ 1(열림)
    "valid":    (N,) bool,                           # False 프레임은 저장 안 함
    "actuator": (N,) "left" 또는 "right",            # ARD: 작업하는 팔
    "images":   {"top": (N, H, W, 3) uint8},         # 선택
}

저장 규칙:
- observation.state = [왼팔 관절, 왼 그리퍼, 오른팔 관절, 오른 그리퍼] (t 시점)
- action            = 같은 순서의 t+1 시점 값
- observation.role  = [1.0] 오른팔이 Actuator / [0.0] 왼팔이 Actuator
- valid가 끊기는 곳에서 에피소드를 나누고, min_len보다 짧은 조각은 버림
"""
import numpy as np

try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ImportError:  # 예전 버전 경로
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

SIDES = ("left", "right")


def state_names(n_joints: int) -> list[str]:
    names = []
    for s in SIDES:
        names += [f"{s}_joint{i + 1}" for i in range(n_joints)] + [f"{s}_gripper"]
    return names


def build_features(n_joints: int, image_shapes: dict | None = None) -> dict:
    """데이터셋에 들어갈 항목과 모양 정의."""
    names = state_names(n_joints)
    features = {
        "observation.state": {"dtype": "float32", "shape": (len(names),), "names": names},
        "action":            {"dtype": "float32", "shape": (len(names),), "names": names},
        "observation.role":  {"dtype": "float32", "shape": (1,), "names": ["actuator_is_right"]},
    }
    for cam, (h, w, c) in (image_shapes or {}).items():
        features[f"observation.images.{cam}"] = {
            "dtype": "video", "shape": (h, w, c), "names": ["height", "width", "channels"]}
    return features


def pack_state(traj: dict) -> np.ndarray:
    """양팔 관절 + 그리퍼를 (N, 16) 한 줄로 묶기."""
    parts = []
    for s in SIDES:
        parts += [traj["q"][s], traj["gripper"][s][:, None]]
    return np.concatenate(parts, axis=1).astype(np.float32)


def split_valid_segments(valid: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """valid가 연속으로 True인 구간 [시작, 끝) 목록. 짧은 구간은 버림."""
    segments, start = [], None
    for i, v in enumerate(np.append(valid, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                segments.append((start, i))
            start = None
    return segments


def create_dataset(repo_id: str, root: str, fps: float, n_joints: int,
                   image_shapes: dict | None = None, robot_type: str = "openarm"):
    """빈 데이터셋 만들기. root 폴더가 이미 있으면 오류가 나니 미리 지울 것."""
    return LeRobotDataset.create(
        repo_id=repo_id, fps=int(round(fps)), root=root, robot_type=robot_type,
        features=build_features(n_joints, image_shapes), use_videos=bool(image_shapes))


def add_robot_episode(dataset, traj: dict, task: str, min_len: int = 10) -> int:
    """궤적 하나를 데이터셋에 추가. 저장된 에피소드 수를 반환 (valid가 끊기면 여러 개)."""
    state = pack_state(traj)
    valid = np.asarray(traj["valid"], dtype=bool) & ~np.isnan(state).any(axis=1)
    role = (np.asarray(traj["actuator"]) == "right").astype(np.float32)[:, None]
    images = traj.get("images", {})

    saved = 0
    for a, b in split_valid_segments(valid, min_len):
        for i in range(a, b):
            nxt = min(i + 1, b - 1)          # 구간 마지막 프레임은 자기 자신
            frame = {
                "observation.state": state[i],
                "action": state[nxt],
                "observation.role": role[i],
                "task": task,
            }
            for cam, imgs in images.items():
                frame[f"observation.images.{cam}"] = imgs[i]
            dataset.add_frame(frame)
        dataset.save_episode()
        saved += 1
    return saved


def export_episodes(trajs: list[dict], task: str, repo_id: str, root: str,
                    n_joints: int, image_shapes: dict | None = None, min_len: int = 10) -> int:
    """궤적 여러 개 → 데이터셋 하나. 저장된 에피소드 수 반환."""
    ds = create_dataset(repo_id, root, trajs[0]["fps"], n_joints, image_shapes)
    total = sum(add_robot_episode(ds, t, task, min_len) for t in trajs)
    if hasattr(ds, "finalize"):              # 최신 버전은 마지막에 꼭 호출해야 함
        ds.finalize()
    return total