from mock_camera import MockFocusCamera
from mock_focuser import MockFocuser
from control.autofocus import AutoFocus
#python -m pytest tests/test_af.py

# indirect proportional 
min_step_size = 10
n_frames = 20

def test_autofocus_converges():
    focuser = MockFocuser()
    camera = MockFocusCamera(focuser)
    
    af = AutoFocus(camera, focuser, exposure=0.1, n_frames=n_frames, min_step_size=min_step_size, initial_step_size=500)
    calc_pos =  af.run()
    
    assert abs(calc_pos - camera.optimal_focus) < min_step_size * 5, f"Expected focus near {camera.optimal_focus}, got {calc_pos}"
    
    
def test_autofocus_from_left():
    focuser = MockFocuser()
    camera = MockFocusCamera(focuser, optimal_focus=7000)
    
    af = AutoFocus(camera, focuser, start_pos=2000, exposure=0.1, n_frames=n_frames, min_step_size=min_step_size, initial_step_size=500)
    calc_pos = af.run()
    
    assert abs(calc_pos - camera.optimal_focus) < af.min_step_size * 5

def test_autofocus_from_right():
    focuser = MockFocuser()
    camera = MockFocusCamera(focuser, optimal_focus=2000)
    
    af = AutoFocus(camera, focuser, start_pos=7000, exposure=0.1, n_frames=n_frames, min_step_size=min_step_size, initial_step_size=500)
    calc_pos = af.run()
    
    assert abs(calc_pos - camera.optimal_focus) < af.min_step_size * 5
    
def test_autofocus_from_optimal():
    focuser = MockFocuser()
    camera = MockFocusCamera(focuser, optimal_focus=5000)
    
    af = AutoFocus(camera, focuser, start_pos=5000, exposure=0.1, n_frames=n_frames, min_step_size=min_step_size, initial_step_size=500)
    calc_pos = af.run()
    
    assert abs(calc_pos - camera.optimal_focus) < af.min_step_size * 5
    
def test_autofocus_poor_seeing():
    focuser = MockFocuser()
    camera = MockFocusCamera(focuser, focus_width=3000)
    
    af = AutoFocus(camera, focuser, n_frames=n_frames, exposure=0.1, min_step_size=min_step_size, initial_step_size=500)
    calc_pos = af.run()
    assert abs(calc_pos - camera.optimal_focus) < min_step_size * 10
    
def test_autofocus_no_noise():
    focuser = MockFocuser()
    camera = MockFocusCamera(focuser, optimal_focus=6000, focus_width=5000, noise_scale=0)
    
    af = AutoFocus(camera, focuser, n_frames=n_frames, start_pos=1000, exposure=0.1, min_step_size=min_step_size, initial_step_size=5000)
    calc_pos = af.run()
    assert abs(calc_pos - camera.optimal_focus) < min_step_size * 2
    
def test_autofocus_no_noise_debug():
    focuser = MockFocuser()
    camera = MockFocusCamera(focuser, optimal_focus=6000, focus_width=5000, noise_scale=0)
    
    # Manuell testen was _direction_test zurückgibt
    af = AutoFocus(camera, focuser, n_frames=1, start_pos=1000, 
                   exposure=0.1, min_step_size=1, initial_step_size=1000)
    af.run()
    
    s_center = af.measure_sharpness(1000)
    s_up = af.measure_sharpness(6000)
    s_down = af.measure_sharpness(0)
    
    print(f"center(1000): {s_center:.4f}")
    print(f"up(6000): {s_up:.4f}")  
    print(f"down(0): {s_down:.4f}")
    print(f"direction: {af._direction_test(1000, 5000)}")