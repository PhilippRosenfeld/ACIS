from mock_camera import MockFocusCamera
from mock_focuser import MockFocuser
from control.autofocus import AutoFocus
#python -m pytest tests/test_af.py

min_step_size = 10
n_frames = 15

def test_autofocus_converges():
    focuser = MockFocuser()
    camera = MockFocusCamera(focuser)
    
    af = AutoFocus(camera, focuser, exposure=0.1, n_frames=n_frames, min_step_size=min_step_size, initial_step_size=500)
    af.run()
    
    assert abs(focuser.get_position() - camera.optimal_focus) < min_step_size * 5, f"Expected focus near {camera.optimal_focus}, got {focuser.get_position()}"
    
    
def test_autofocus_from_left():
    focuser = MockFocuser()
    camera = MockFocusCamera(focuser, optimal_focus=7000)
    
    af = AutoFocus(camera, focuser, start_pos=2000, exposure=0.1, n_frames=n_frames, min_step_size=min_step_size, initial_step_size=500)
    af.run()
    
    assert abs(focuser.get_position() - camera.optimal_focus) < af.min_step_size * 5

def test_autofocus_from_right():
    focuser = MockFocuser()
    camera = MockFocusCamera(focuser, optimal_focus=2000, focus_width=3000)
    
    af = AutoFocus(camera, focuser, start_pos=7000, exposure=0.1, n_frames=n_frames, min_step_size=min_step_size, initial_step_size=500)
    af.run()
    
    assert abs(focuser.get_position() - camera.optimal_focus) < af.min_step_size * 5
    
def test_autofocus_from_optimal():
    focuser = MockFocuser()
    camera = MockFocusCamera(focuser, optimal_focus=5000)
    
    af = AutoFocus(camera, focuser, start_pos=5000, exposure=0.1, n_frames=n_frames, min_step_size=min_step_size, initial_step_size=500)
    af.run()
    
    assert abs(focuser.get_position() - camera.optimal_focus) < af.min_step_size * 5
    