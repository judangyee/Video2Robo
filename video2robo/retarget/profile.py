"""로봇 파일(.urdf / MuJoCo .xml / .yaml) → IK에 필요한 값. 코드는 특정 로봇을 모른다.

    p = load_profile("아무로봇.urdf")
    solver = IKSolver(p.model, p.arms)
    Q, ok = solve_trajectory(solver, targets, q0=p.q_home)

왼팔/오른팔은 관절 트리와 이름(left/right, l/r)으로 찾는다. 못 찾으면 추측하지 않고 오류를 낸다.
자동 인식이 틀리거나 실패하면 YAML로 필요한 것만 지정한다. model 외에는 전부 선택:
    name: 로봇 이름
    model: robot.urdf                  # 이 YAML 파일 기준 상대 경로
    arms:
      left:
        joints: [어깨 → 손목 순서의 관절 이름, ...]
        home: [IK 시작 각도, ...]      # rad, joints와 같은 순서
        site: 추적할 site 이름         # 없으면 마지막 관절 위치(손목)
        tcp_offset: [x, y, z]          # site 좌표계에서 본 집는 지점 [m], 없으면 0
      right: ...
"""
import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml

SIDES = ("left", "right")
MIN_ARM_JOINTS = 4  # 이보다 짧은 가지(목, 바퀴, 눈)는 팔로 보지 않음
NOT_ARM = re.compile(r"finger|thumb|gripper|jaw|knuckle|pinky|hip|knee|ankle|thigh|wheel|hand(?![a-z])"
                     r"|(?<![a-z])(leg|toe|index|middle|ring|little)(?![a-z])", re.I)


@dataclass
class RobotProfile:
    name: str
    model: mujoco.MjModel
    arms: dict          # {"left": (관절 이름들, site 이름), ...} — IKSolver에 그대로 넘김
    q_home: np.ndarray  # 전체 관절 시작 각도 — solve_trajectory의 q0
    tcp_offset: dict    # {"left": (3,), "right": (3,)} [m]


# ── 1. 파일 읽기 ─────────────────────────────────────────
def _load_spec(path: Path) -> mujoco.MjSpec:
    if path.suffix.lower() != ".urdf":
        return mujoco.MjSpec.from_file(str(path))
    # IK에는 관절 구조만 필요하다. 형상과 질량을 지우면 mesh 파일이 없거나 관성값이 잘못된 URDF도 읽힌다.
    # ponytail: 그래서 이 모델은 IK 전용. 충돌 검사나 동역학이 필요해지면 원본을 따로 로드할 것.
    root = ET.parse(path).getroot()
    for link in root.iter("link"):
        for tag in ("visual", "collision", "inertial"):
            for el in link.findall(tag):
                link.remove(el)
    for el in root.findall("mujoco"):
        root.remove(el)
    ET.SubElement(ET.SubElement(root, "mujoco"), "compiler", fusestatic="false",
                  boundmass="1e-3", boundinertia="1e-6")
    return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))


# ── 2. 팔 인식 ──────────────────────────────────────────
def _side(name: str) -> str | None:
    """이름에서 왼쪽/오른쪽 찾기: arm_left_1, LShoulder, LARM_WRIST_R(→ left, R은 roll), joint_1_r ..."""
    full = [s for s in SIDES if s in name.lower()]
    if full:
        return full[0] if len(full) == 1 else None
    words = [w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", name)]
    return next((s for w in words for s in SIDES if w in (s[0], s[0] + "arm")), None)


def find_arms(m: mujoco.MjModel) -> dict:
    """관절 트리에서 갈라지지 않는 회전 관절 사슬을 찾아 {"left": [관절 이름, ...], "right": ...}"""
    joints = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
              and not NOT_ARM.search(m.joint(j).name)]
    last_on_body, parent = {}, {}
    for j in joints:                       # MuJoCo 관절 번호는 항상 부모가 먼저
        b = m.jnt_bodyid[j]
        while b and b not in last_on_body:
            b = m.body_parentid[b]
        parent[j] = last_on_body.get(b)
        last_on_body[m.jnt_bodyid[j]] = j

    n_children = Counter(parent.values())
    chains, chain_of = [], {}
    for j in joints:
        p = parent[j]
        if p is not None and n_children[p] == 1 and _side(m.joint(p).name) == _side(m.joint(j).name):
            chain_of[j] = chain_of[p]
        else:
            chain_of[j] = []
            chains.append(chain_of[j])
        chain_of[j].append(j)

    arms = {}
    for s in SIDES:
        found = []
        for c in chains:
            p = parent[c[0]]
            is_hand = p is not None and _side(m.joint(p).name) == s   # 같은 쪽 팔에 달린 손가락 등
            if _side(m.joint(c[0]).name) == s and len(c) >= MIN_ARM_JOINTS and not is_hand:
                found.append([m.joint(j).name for j in c])
        if len(found) != 1:
            raise ValueError(f"{s} 팔을 자동으로 찾지 못함 (후보: {found}). YAML의 arms.{s}.joints에 직접 적어주세요.\n"
                             f"모델의 관절: {[m.joint(j).name for j in range(m.njnt)]}")
        arms[s] = found[0]
    return arms


# ── 3. 시작 자세 ───────────────────────────────────────── 
"""수정필요"""
def _default_home(m: mujoco.MjModel, name: str) -> float:
    """모델의 home 키 → 없으면 0 → 0이 관절 한계에 걸리면(팔꿈치 등) 가동 범위의 중간."""
    j = m.joint(name)
    if "home" in (m.key(i).name for i in range(m.nkey)):
        return float(m.key("home").qpos[j.qposadr[0]])
    lo, hi = j.range
    margin = 0.01 * (hi - lo)
    return 0.0 if not j.limited[0] or lo + margin < 0 < hi - margin else float((lo + hi) / 2)


# ── 4. 전체 조립 ─────────────────────────────────────────
def load_profile(path) -> RobotProfile:
    path = Path(path)
    cfg = {"model": path.name}
    if path.suffix.lower() in (".yaml", ".yml"):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict) or "model" not in cfg:
            raise ValueError(f"{path}: 'model: 로봇.urdf' 항목이 필요합니다")
    spec = _load_spec(path.parent / cfg["model"])
    model = spec.compile()

    given = cfg.get("arms") or {}
    given = {s: given.get(s) or {} for s in SIDES}
    found = {} if all("joints" in given[s] for s in SIDES) else find_arms(model)

    arms, home, tcp_offset = {}, {}, {}
    for s in SIDES:
        joints = given[s].get("joints") or found[s]
        missing = set(joints) - {model.joint(j).name for j in range(model.njnt)}
        if missing:
            raise ValueError(f"{path}: 모델에 없는 관절 {sorted(missing)}")
        q = given[s].get("home") or [_default_home(model, j) for j in joints]
        if len(q) != len(joints):
            raise ValueError(f"{path}: {s} 팔의 home {len(q)}개 ≠ joints {len(joints)}개")
        site = given[s].get("site")
        if site is None:
            site = f"{s}_wrist_auto"
            wrist = model.joint(joints[-1])
            spec.body(model.body(wrist.bodyid[0]).name).add_site(name=site, pos=wrist.pos)
        arms[s] = (joints, site)
        home.update(zip(joints, q))        # IKSolver와 같은 순서, 공유 관절은 한 번만
        tcp_offset[s] = np.array(given[s].get("tcp_offset", [0, 0, 0]), dtype=float)

    return RobotProfile(cfg.get("name", path.stem), spec.compile(), arms,
                        np.array(list(home.values()), dtype=float), tcp_offset)


if __name__ == "__main__":  # 인식 결과 확인: python -m video2robo.retarget.profile 로봇.urdf
    import sys
    p = load_profile(sys.argv[1])
    print(p.name)
    for side, (joints, site) in p.arms.items():
        print(f"  {side}: 관절 {len(joints)}개 {joints}, 추적 지점 {site}")