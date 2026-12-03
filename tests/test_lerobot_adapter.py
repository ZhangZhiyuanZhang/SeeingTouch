import numpy as np
import pytest
import torch

from seeingtouch.inference.lerobot_adapter import JOINTS, SafetyFilter, SeeingTouchLeRobotPolicy, run_episode


class FakeRuntime:
    """Stands in for ResNetFMRuntime: returns a constant normalised chunk (no checkpoint needed)."""

    seeing_mode = "vision_led"

    def __init__(self):
        from types import SimpleNamespace

        self.config = SimpleNamespace(uses_tactile=False, n_action_steps=30)
        self.stats = {"action_mean": torch.zeros(7), "action_std": torch.ones(7)}
        self.calls = 0

    def reset(self):
        pass

    def make_batch(self, front, wrist, state):
        assert front.shape == (480, 640, 3) and state.shape == (7,)
        return {}

    def select_action(self, batch):
        self.calls += 1
        return torch.full((1, 7), 100.0)  # deliberately far away: must be limited by the safety filter

    def denormalize(self, a):
        return a.numpy()


class MockRobot:
    is_mock = True

    def __init__(self):
        self.q = np.zeros(7, np.float32)
        self.sent = []

    def get_observation(self):
        obs = {f"{j}.pos": float(v) for j, v in zip(JOINTS, self.q)}
        obs.update(front=np.zeros((480, 640, 3), np.uint8), wrist=np.zeros((480, 640, 3), np.uint8))
        return obs

    def send_action(self, a):
        self.sent.append(a)
        self.q = np.array([a[f"{j}.pos"] for j in JOINTS], np.float32)


def _safety():
    return SafetyFilter(lower=np.full(7, -90.0), upper=np.full(7, 90.0), max_step=np.full(7, 2.0))


def test_safety_filter_limits_steps_and_rejects_nan():
    s = _safety()
    s.reset(np.zeros(7))
    a = s(np.full(7, 50.0))
    assert np.allclose(a, 2.0)
    with pytest.raises(RuntimeError):
        s(np.full(7, np.nan))
    with pytest.raises(ValueError):
        SafetyFilter(lower=np.ones(7), upper=np.zeros(7), max_step=np.ones(7))


def test_run_episode_with_mock_robot_respects_limits():
    robot, policy = MockRobot(), SeeingTouchLeRobotPolicy(None, runtime=FakeRuntime())
    assert policy.requires_led_display
    out = run_episode(robot, policy, _safety(), fps=200, max_duration_s=0.15)
    assert out["steps"] > 3
    q = np.array([[a[f"{j}.pos"] for j in JOINTS] for a in robot.sent])
    assert np.abs(np.diff(np.vstack([np.zeros(7), q]), axis=0)).max() <= 2.0 + 1e-5 and q.max() <= 90.0


def test_refuses_real_robot_without_explicit_permission():
    class RealLooking(MockRobot):
        is_mock = False

    with pytest.raises(PermissionError):
        run_episode(RealLooking(), SeeingTouchLeRobotPolicy(None, runtime=FakeRuntime()), _safety(), max_duration_s=0.1)
