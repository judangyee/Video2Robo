"""양팔 역기구학: 양손 TCP 목표 좌표 → 전체 관절 각도.

- 좌표는 MuJoCo 모델 월드 기준. 책상 → 로봇 변환은 frames.py에서.
- 방법: Damped Least Squares. 양손 오차를 한 행렬로 쌓아 한 번에 푼다.
"""
from dataclasses import dataclass
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R


@dataclass
class IKResult:
    q: np.ndarray          # 전체 관절 각도 (모든 팔)
    q_arm: dict            # {"left": 왼팔 관절 각도, "right": ...}
    pos_err: dict          # {"left": 남은 위치 오차[m], ...}
    rot_err: dict          # {"left": 남은 회전 오차[rad], ...}
    success: dict          # {"left": True/False, ...}


class IKSolver:
    def __init__(self, model: mujoco.MjModel, arms: dict,
                 rot_weight: float = 0.3, damping: float = 1e-2, max_iters: int = 200,
                 tol_pos: float = 1e-3, tol_rot: float = 1e-2):
        """arms = {"left": (["l_j1", ...], "left_tcp"), "right": (["r_j1", ...], "right_tcp")}"""
        self.m = model
        self.d = mujoco.MjData(model)
        self.rot_weight, self.damping, self.max_iters = rot_weight, damping, max_iters
        self.tol_pos, self.tol_rot = tol_pos, tol_rot

        # 팔별 손끝(site) 번호
        self.site_id = {}
        for side, (_, tcp) in arms.items():
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tcp)
            if sid < 0:
                raise ValueError(f"모델에 site '{tcp}'가 없음")
            self.site_id[side] = sid

        # 전체 관절 목록 (중복 제거, 순서 유지) + 팔별로 어느 칸인지
        all_names = list(dict.fromkeys(n for joints, _ in arms.values() for n in joints))
        jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in all_names]
        if min(jids) < 0:
            raise ValueError(f"모델에 없는 관절이 있음: {all_names}")
        self.arm_idx = {side: np.array([all_names.index(n) for n in joints])
                        for side, (joints, _) in arms.items()}

        self.qadr = model.jnt_qposadr[jids]
        self.dadr = model.jnt_dofadr[jids]
        limited = model.jnt_limited[jids].astype(bool)
        self.lower = np.where(limited, model.jnt_range[jids, 0], -np.inf)
        self.upper = np.where(limited, model.jnt_range[jids, 1], np.inf)

    @property
    def sides(self):
        return list(self.site_id)

    def fk(self, q: np.ndarray) -> dict:
        """전체 관절 각도 → {"left": (위치(3,), 방향(3,3)), "right": ...}"""
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)   # 야코비안 계산에 필요
        return {s: (self.d.site_xpos[sid].copy(), self.d.site_xmat[sid].reshape(3, 3).copy())
                for s, sid in self.site_id.items()}

    def _errors(self, q, targets: dict) -> dict:
        """{"left": (위치 오차, 회전 오차 or None), ...} — 목표가 있는 팔만."""
        poses = self.fk(q)
        out = {}
        for s, (t_pos, t_rot) in targets.items():
            pos, mat = poses[s]
            e_p = t_pos - pos
            e_r = None
            if t_rot is not None and self.rot_weight > 0:
                e_r = R.from_matrix(t_rot @ mat.T).as_rotvec()
            out[s] = (e_p, e_r)
        return out

    def _done(self, e_p, e_r) -> bool:
        return np.linalg.norm(e_p) < self.tol_pos and (e_r is None or np.linalg.norm(e_r) < self.tol_rot)

    def solve(self, targets: dict, q_init=None) -> IKResult:
        """targets = {"left": (위치(3,), 방향(3,3) 또는 None), "right": ...}
        목표가 없는 팔은 빼고 넣으면 그 팔은 제자리에 둔다."""
        q = self.m.qpos0[self.qadr].copy() if q_init is None else np.array(q_init, dtype=float)
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))

        for _ in range(self.max_iters):
            errs = self._errors(q, targets)
            if all(self._done(*errs[s]) for s in errs):
                break

            # 양손 오차와 야코비안을 한 행렬로 쌓기
            J_rows, e_rows = [], []
            for s, (e_p, e_r) in errs.items():
                mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.site_id[s])
                J_rows.append(jacp[:, self.dadr].copy())
                e_rows.append(e_p)
                if e_r is not None:
                    J_rows.append(self.rot_weight * jacr[:, self.dadr])
                    e_rows.append(self.rot_weight * e_r)
            J, e = np.vstack(J_rows), np.concatenate(e_rows)

            dq = J.T @ np.linalg.solve(J @ J.T + self.damping ** 2 * np.eye(len(e)), e)
            q = np.clip(q + dq, self.lower, self.upper)

        errs = self._errors(q, targets)
        return IKResult(
            q=q,
            q_arm={s: q[idx] for s, idx in self.arm_idx.items()},
            pos_err={s: float(np.linalg.norm(errs[s][0])) for s in errs},
            rot_err={s: 0.0 if errs[s][1] is None else float(np.linalg.norm(errs[s][1])) for s in errs},
            success={s: self._done(*errs[s]) for s in errs},
        )


def solve_trajectory(solver: IKSolver, targets: dict, valid: dict | None = None, q0=None):
    """프레임 전체 양팔 IK. 이전 프레임 해에서 출발해 관절이 튀지 않게 함.

    targets = {"left": (positions (N,3), rotations (N,3,3) 또는 None), "right": ...}
    valid   = {"left": (N,) bool, "right": ...}  — False인 프레임은 그 팔만 건너뜀
    반환: Q = {"left": (N, J) 실패는 NaN, ...}, ok = {"left": (N,), ...}
    """
    n = len(next(iter(targets.values()))[0])
    Q = {s: np.full((n, len(solver.arm_idx[s])), np.nan) for s in targets}
    ok = {s: np.zeros(n, dtype=bool) for s in targets}
    q = None if q0 is None else np.array(q0, dtype=float)

    for i in range(n):
        frame = {s: (P[i], None if Rm is None else Rm[i])
                 for s, (P, Rm) in targets.items()
                 if valid is None or valid[s][i]}
        if not frame:
            continue
        res = solver.solve(frame, q_init=q)
        q_next = res.q.copy() if q is None else q.copy()
        for s in frame:
            if res.success[s]:
                Q[s][i], ok[s][i] = res.q_arm[s], True
                q_next[solver.arm_idx[s]] = res.q_arm[s]   # 성공한 팔만 다음 출발점 갱신
        q = q_next
    return Q, ok