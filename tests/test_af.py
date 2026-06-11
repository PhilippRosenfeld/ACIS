from mock_camera import MockFocusCamera
from mock_focuser import MockFocuser
from control.autofocus import AutoFocus
import numpy as np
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