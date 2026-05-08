from mock_camera import MockCamera
from control.autoexposure import AutoExposure
#python -m pytest tests/test_ae.py


def test_autoexposure_converges():
    camera = MockCamera()
    ae = AutoExposure(camera, exposure_min=0.001, exposure_max=100.0)
    ae.run()
    assert ae.current_exposure > 0
    assert ae.current_exposure >= 0.001
    assert ae.current_exposure <= 1.0


def test_autoexposure_not_saturated():
    camera = MockCamera()
    ae = AutoExposure(camera, exposure_min=0.001, exposure_max=100.0)
    ae.run()
    frame = camera.capture(ae.current_exposure)
    assert not ae.saturated(frame)