"""실행: python -m pytest tests"""
import numpy as np
import pytest

from video2robo.retarget.ik import IKSolver, solve_trajectory
from video2robo.retarget.profile import _side, load_profile

NAMES = {"left": "arm_left_{}", "right": "arm_right_{}"}


def _write_urdf(tmp_path, n_joints=6, names=NAMES):
    """몸통 1축 + 양팔 + 그리퍼 + 다리. mesh 파일은 일부러 없는 경로."""
    axes = ["0 0 1", "0 1 0", "1 0 0"]
    mesh = '<visual><geometry><mesh filename="package://nowhere/a.dae"/></geometry></visual>'
    xml = f'<link name="base">{mesh}</link>'

    def add(name, parent, axis, xyz, lim="-2 2"):
        nonlocal xml
        lo, hi = lim.split()
        xml += (f'<link name="{name}_link">{mesh}</link><joint name="{name}" type="revolute">'
                f'<parent link="{parent}"/><child link="{name}_link"/><origin xyz="{xyz}"/><axis xyz="{axis}"/>'
                f'<limit lower="{lo}" upper="{hi}" effort="1" velocity="1"/></joint>')
        return f"{name}_link"

    torso = add("torso", "base", "0 0 1", "0 0 0.5")
    for side, y in (("left", 0.2), ("right", -0.2)):
        parent = torso
        for i in range(n_joints):
            parent = add(names[side].format(i), parent, axes[i % 3], f"0 {y} 0" if i == 0 else "0.1 0 0",
                         "0 2" if i == 1 else "-2 2")
        add(f"{side}_gripper", parent, "0 0 1", "0.05 0 0")
        parent = "base"
        for part in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"):
            parent = add(f"{side}_{part}", parent, "0 1 0", "0 0 -0.1")
    path = tmp_path / "robot.urdf"
    path.write_text(f'<robot name="toy">{xml}</robot>')
    return path


@pytest.mark.parametrize("n_joints", [5, 6, 7])
def test_urdf_only(tmp_path, n_joints):
    p = load_profile(_write_urdf(tmp_path, n_joints))
    for s in ("left", "right"):
        assert p.arms[s][0] == [f"arm_{s}_{i}" for i in range(n_joints)]  # 몸통/그리퍼/다리 제외
    assert p.q_home[1] == pytest.approx(1.0)  # 한계(0)에 걸린 관절은 범위 중간에서 시작

    solver = IKSolver(p.model, p.arms)
    goal = solver.fk(p.q_home + 0.1)
    targets = {s: (pos[None], rot[None]) for s, (pos, rot) in goal.items()}
    _, ok = solve_trajectory(solver, targets, q0=p.q_home)
    assert ok["left"].all() and ok["right"].all()


def test_unknown_names_fail_then_yaml_fixes_it(tmp_path):
    names = {"left": "a1_{}", "right": "a2_{}"}
    urdf = _write_urdf(tmp_path, 6, names)
    with pytest.raises(ValueError, match="YAML"):
        load_profile(urdf)

    arms = "".join(f"  {s}: {{joints: {[n.format(i) for i in range(6)]}}}\n" for s, n in names.items())
    path = tmp_path / "robot.yaml"
    path.write_text(f"model: robot.urdf\narms:\n{arms}")
    assert load_profile(path).arms["left"][0][0] == "a1_0"

    path.write_text(path.read_text().replace("a1_0", "typo"))
    with pytest.raises(ValueError, match="typo"):
        load_profile(path)


@pytest.mark.parametrize("name, side", [
    ("openarm_left_joint1", "left"), ("RShoulderPitch", "right"), ("l_elbow", "left"),
    ("yumi_joint_1_r", "right"), ("LARM_WRIST_R", "left"), ("torso_yaw", None), ("elbow_roll", None)])
def test_side(name, side):
    assert _side(name) == side


def test_hand_direction(tmp_path):
    urdf = _write_urdf(tmp_path)
    H = load_profile(urdf).hand_in_site["left"]   # 그리퍼: 손목의 +x 쪽에 있고 z축으로 회전
    assert np.allclose(H[:, 2], [1, 0, 0]) and np.allclose(abs(H[:, 1]), [0, 1, 0])
    assert np.isclose(np.linalg.det(H), 1)

    urdf.write_text(urdf.read_text().replace('name="left_gripper" type="revolute"',
                                             'name="left_gripper" type="fixed"'))
    with pytest.raises(ValueError, match="hand_z"):
        load_profile(urdf)
    path = tmp_path / "robot.yaml"
    path.write_text("model: robot.urdf\narms:\n  left: {hand_z: [0, 0, -2], hand_y: [0, 1, 0]}\n")
    assert np.allclose(load_profile(path).hand_in_site["left"][:, 2], [0, 0, -1])
