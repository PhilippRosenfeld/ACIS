import pytest

from mock_camera import MockFocusCamera
from mock_focuser import MockFocuser
from control.autofocus import AutoFocus
import numpy as np
import os
#python -m pytest tests/test_af.py

# indirect proportional 
min_step_size = 10
n_frames = 20
acceptable_error_coeff = 10

def test_autofocus_converges():
    np.random.seed(42)
    focuser = MockFocuser()
    camera = MockFocusCamera(focuser)
    
    af = AutoFocus(camera, focuser, exposure=0.1, n_frames=n_frames, min_step_size=min_step_size, initial_step_size=500)
    calc_pos =  af.run()
    
    assert abs(calc_pos - camera.optimal_focus) < min_step_size * acceptable_error_coeff, f"Expected focus near {camera.optimal_focus}, got {calc_pos}"
    
    
def test_autofocus_from_left():
    np.random.seed(42)
    focuser = MockFocuser()
    camera = MockFocusCamera(focuser, optimal_focus=7000)
    
    af = AutoFocus(camera, focuser, start_pos=2000, exposure=0.1, n_frames=n_frames, min_step_size=min_step_size, initial_step_size=500)
    calc_pos = af.run()
    
    assert abs(calc_pos - camera.optimal_focus) < af.min_step_size * acceptable_error_coeff

def test_autofocus_from_right():
    np.random.seed(42)
    focuser = MockFocuser()
    camera = MockFocusCamera(focuser, optimal_focus=2000)
    
    af = AutoFocus(camera, focuser, start_pos=7000, exposure=0.1, n_frames=n_frames, min_step_size=min_step_size, initial_step_size=500)
    calc_pos = af.run()
    
    assert abs(calc_pos - camera.optimal_focus) < af.min_step_size * acceptable_error_coeff
    
def test_autofocus_from_optimal():
    np.random.seed(42)
    focuser = MockFocuser()
    camera = MockFocusCamera(focuser, optimal_focus=5000)
    
    af = AutoFocus(camera, focuser, start_pos=5000, exposure=0.1, n_frames=n_frames, min_step_size=min_step_size, initial_step_size=500)
    calc_pos = af.run()
    
    assert abs(calc_pos - camera.optimal_focus) < af.min_step_size * acceptable_error_coeff
    
def test_autofocus_poor_seeing():
    np.random.seed(42)
    focuser = MockFocuser()
    camera = MockFocusCamera(focuser, focus_width=2000)
    
    af = AutoFocus(camera, focuser, n_frames=n_frames, exposure=0.1, min_step_size=min_step_size, initial_step_size=500)
    calc_pos = af.run()
    assert abs(calc_pos - camera.optimal_focus) < min_step_size * (acceptable_error_coeff * 4)
    
def test_autofocus_no_noise():
    np.random.seed(42)
    focuser = MockFocuser()
    camera = MockFocusCamera(focuser, optimal_focus=6000, focus_width=5000, noise_scale=0)
    
    af = AutoFocus(camera, focuser, n_frames=n_frames, start_pos=1000, exposure=0.1, min_step_size=min_step_size, initial_step_size=5000)
    calc_pos = af.run()
    assert abs(calc_pos - camera.optimal_focus) < min_step_size * (acceptable_error_coeff/2)
    
def test_measure_sharpness_debug_save(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs('af_debug', exist_ok=True)

    focuser = MockFocuser()
    camera = MockFocusCamera(focuser)

    af = AutoFocus(camera, focuser, metric='brenner', n_frames=2, debug_save=True)
    af.measure_sharpness(position=9000)

    saved_files = list((tmp_path / 'af_debug').glob('*.fits'))
    assert len(saved_files) == 2


def test_direction_test_plateau_detection():
    """A camera that always returns an identical frame produces equal
    sharpness at center/up/down, forcing the plateau branch."""
    focuser = MockFocuser()

    class _FlatCamera:
        def capture(self, exposure_s):
            return np.full((50, 50), 1000, dtype=np.uint16)

    af = AutoFocus(_FlatCamera(), focuser, metric='brenner',
                   n_frames=1, min_step_size=10)
    direction, step_size = af._direction_test(position=9000, step_size=100)

    assert direction == 0
    assert step_size == 100  # plateau detected immediately, step not halved


def test_direction_test_converges_below_min_step_size():
    """If step_size < min_step_size from the start, must return
    immediately with direction=0 without capturing any frames."""
    focuser = MockFocuser()

    class _CountingCamera:
        def __init__(self):
            self.call_count = 0
        def capture(self, exposure_s):
            self.call_count += 1
            return np.full((50, 50), 1000, dtype=np.uint16)

    camera = _CountingCamera()
    af = AutoFocus(camera, focuser, min_step_size=50)
    direction, step_size = af._direction_test(position=9000, step_size=10)

    assert direction == 0
    assert step_size == 10
    assert camera.call_count == 0


def test_hill_climb_clips_to_focuser_bounds():
    """new_pos must never exceed the focuser's valid range, even with
    a large step size near the boundary."""
    focuser = MockFocuser(max_step=1000)
    camera = MockFocusCamera(focuser, optimal_focus=500)

    af = AutoFocus(camera, focuser, metric='brenner', n_frames=1,
                   min_step_size=50, initial_step_size=2000)

    best_pos, _ = af.hill_climb(start_pos=900, step_size=2000)
    assert 0 <= best_pos <= focuser.max_step


def test_sharpness_metric_raises_on_unknown_metric():
    focuser = MockFocuser()
    camera = MockFocusCamera(focuser)

    af = AutoFocus(camera, focuser, metric='not_a_real_metric')
    frame = np.zeros((50, 50), dtype=np.uint16)

    with pytest.raises(ValueError, match="Unsupported sharpness metric"):
        af._sharpness_metric(frame)


def test_run_creates_debug_dir_when_enabled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    focuser = MockFocuser()
    camera = MockFocusCamera(focuser, optimal_focus=9000)

    af = AutoFocus(camera, focuser, metric='brenner', n_frames=1,
                   min_step_size=500, initial_step_size=1000, debug_save=True)
    af.run()

    assert os.path.isdir('af_debug')