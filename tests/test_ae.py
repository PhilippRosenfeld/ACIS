from mock_camera import MockCamera
from control.autoexposure import AutoExposure
import numpy as np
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
    
def test_saturated_returns_true_when_over_threshold():
    camera = MockCamera()
    ae = AutoExposure(camera, exposure_min=0.001, exposure_max=100.0, target_percentile=99.99)

    frame = np.full((100, 100), 65500, dtype=np.uint16)
    assert ae.saturated(frame)  


def test_saturated_returns_false_for_normal_frame():
    camera = MockCamera()
    ae = AutoExposure(camera, exposure_min=0.001, exposure_max=100.0, target_percentile=99.99)

    frame = np.full((100, 100), 20000, dtype=np.uint16)
    assert not ae.saturated(frame)


def test_coarse_search_falls_back_to_exposure_max():
    """With an exposure_max small enough that the brightness never
    enters the 10-90% window, _coarse_search must fall back to
    exposure_max."""
    camera = MockCamera()
    # MockCamera: brightness = min(exposure_s * 100000, max_adu).
    # At exposure_max=0.0005, brightness stays well under 10% of max_adu.
    ae = AutoExposure(camera, exposure_min=0.0001, exposure_max=0.0005,
                      target_percentile=90)

    result = ae._coarse_search()
    assert result == ae.exposure_max


def test_run_warns_when_not_converged(caplog):
    """With only 1 iteration allowed, run() should not have time to
    converge and must log a warning."""
    import logging
    camera = MockCamera()
    ae = AutoExposure(camera, exposure_min=0.001, exposure_max=100.0)

    with caplog.at_level(logging.WARNING):
        result = ae.run(max_iterations=1)

    assert 'Did not converge' in caplog.text
    assert isinstance(result, float)


def test_adjust_exposure_handles_zero_brightness():
    camera = MockCamera()
    ae = AutoExposure(camera, exposure_min=0.001, exposure_max=0.5)

    result = ae.adjust_exposure(current_brightness=0)
    assert result == ae.exposure_max