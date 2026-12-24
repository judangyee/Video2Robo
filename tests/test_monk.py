import numpy as np

from video2robo.monk import make_fake_episode


def test_fake_episode_matches_schema():
    ep = make_fake_episode(duration=2.0, fps=30.0)
    n, h = len(ep.t), ep.hands
    for side in ("left", "right"):
        R = getattr(h, f"{side}_rotation")
        assert getattr(h, f"{side}_position").shape == (n, 3)
        assert getattr(h, f"{side}_pinch_dist").shape == (n,)
        assert R.shape == (n, 3, 3) and np.allclose(np.linalg.det(R), 1)
        assert np.allclose(R[:, :, 2], [0, 0, -1])  # 손끝이 아래를 향함
    assert h.confidence.shape == (n,)
    assert h.right_pinch_dist[0] > h.right_pinch_dist[-1]  # 후반에 집기
