"""
tests/test_objectSearch.py — Unit tests for the spiral object search.
#python -m pytest tests/test_objectSearch.py
"""

import os
import numpy as np
from control.objectSearch import ObjectSearch


# ---------------------------------------------------------------
# Lightweight local mocks, consistent with MockCamera/MockFocuser style
# ---------------------------------------------------------------

class MockTelescope:
    """Mock telescope for testing purposes"""

    def __init__(self):
        self.offset_calls = []

    def offset_arcsec(self, d_ra, d_dec):
        self.offset_calls.append((d_ra, d_dec))


class ScriptedCamera:
    """
    Mock camera that returns a pre-defined sequence of frames, one per
    capture() call, then repeats the last frame if exhausted.
    """

    def __init__(self, frames):
        self.frames = frames
        self.call_count = 0

    def capture(self, exposure_s):
        idx = min(self.call_count, len(self.frames) - 1)
        self.call_count += 1
        return self.frames[idx]


class FlatCamera:
    """Mock camera that always returns the same frame, regardless of
    position or call count."""

    def __init__(self, frame):
        self.frame = frame
        self.call_count = 0

    def capture(self, exposure_s):
        self.call_count += 1
        return self.frame.copy()


# ---------------------------------------------------------------
# Synthetic frame helpers
# ---------------------------------------------------------------

def make_empty_frame(size=256, background=300):
    rng = np.random.default_rng(0)
    return rng.normal(background, 20, size=(size, size)).astype(np.float32)


def make_object_frame(size=256, background=300, peak=40000, radius=20):
    rng = np.random.default_rng(0)
    frame = rng.normal(background, 20, size=(size, size)).astype(np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size // 2, size // 2
    blob = peak * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * radius ** 2)))
    return frame + blob


def make_hot_pixel_frame(size=256, background=300):
    rng = np.random.default_rng(0)
    frame = rng.normal(background, 20, size=(size, size)).astype(np.float32)
    frame[size // 2, size // 2] = 65000
    return frame


# ---------------------------------------------------------------
# object_detected()
# ---------------------------------------------------------------

def test_object_detected_true_for_extended_bright_object():
    search = ObjectSearch(telescope=MockTelescope(), camera=FlatCamera(make_object_frame()))
    assert search.object_detected(make_object_frame())

def test_object_detected_false_for_empty_frame():
    search = ObjectSearch(telescope=MockTelescope(), camera=FlatCamera(make_empty_frame()))
    assert not search.object_detected(make_empty_frame())


def test_object_detected_false_for_hot_pixel():
    """A single saturated pixel (point source / cosmic ray) must not
    be mistaken for an extended object -- fails the area criterion
    even though it passes the contrast criterion."""
    search = ObjectSearch(telescope=MockTelescope(), camera=FlatCamera(make_hot_pixel_frame()))
    assert not search.object_detected(make_hot_pixel_frame())


def test_object_detected_respects_contrast_ratio():
    """A dim, low-contrast blob should not trigger detection even if
    it covers a large area."""
    rng = np.random.default_rng(0)
    frame = rng.normal(1000, 20, size=(256, 256)).astype(np.float32)
    frame[100:150, 100:150] += 50  # slight bump, contrast ratio too low

    search = ObjectSearch(telescope=MockTelescope(), camera=FlatCamera(frame))
    assert not search.object_detected(frame)     


# ---------------------------------------------------------------
# _spiral_directions()
# ---------------------------------------------------------------

def test_spiral_directions_pattern():
    """Verifies the spiral expands correctly: 1,1,2,2,3,3,... steps
    per leg, cycling right/up/left/down."""
    search = ObjectSearch(telescope=MockTelescope(), camera=FlatCamera(make_empty_frame()),
                          step_size_arcsec=10.0)
    gen = search._spiral_directions()

    assert next(gen) == (10.0, 0.0)
    assert next(gen) == (0.0, 10.0)
    assert next(gen) == (-10.0, 0.0)
    assert next(gen) == (-10.0, 0.0)
    assert next(gen) == (0.0, -10.0)
    assert next(gen) == (0.0, -10.0)
    for _ in range(3):
        assert next(gen) == (10.0, 0.0)


def test_spiral_directions_scales_with_step_size():
    search = ObjectSearch(telescope=MockTelescope(), camera=FlatCamera(make_empty_frame()),
                          step_size_arcsec=140.0)
    gen = search._spiral_directions()
    dx, dy = next(gen)
    assert dx == 140.0 and dy == 0.0


# ---------------------------------------------------------------
# run()
# ---------------------------------------------------------------

def test_run_finds_object_immediately():
    """If the object is already in the FoV, run() must return True
    without moving the telescope."""
    telescope = MockTelescope()
    camera = ScriptedCamera([make_object_frame()])

    search = ObjectSearch(telescope=telescope, camera=camera, max_steps=10)
    result = search.run()

    assert result is True
    assert telescope.offset_calls == []


def test_run_finds_object_after_moving():
    """Object is not initially visible, but appears after a few
    spiral steps."""
    telescope = MockTelescope()
    camera = ScriptedCamera([
        make_empty_frame(), make_empty_frame(),
        make_empty_frame(), make_object_frame(),
    ])

    search = ObjectSearch(telescope=telescope, camera=camera, max_steps=10)
    result = search.run()

    assert result is True
    assert len(telescope.offset_calls) == 3


def test_run_returns_false_when_not_found():
    """If the object is never found within max_steps, run() must
    return False and respect the step limit."""
    telescope = MockTelescope()
    camera = FlatCamera(make_empty_frame())

    search = ObjectSearch(telescope=telescope, camera=camera, max_steps=5)
    result = search.run()

    assert result is False
    assert len(telescope.offset_calls) == 5
    assert camera.call_count == 6  # initial check + 5 spiral steps


def test_run_passes_correct_exposure_to_camera():
    telescope = MockTelescope()
    camera = ScriptedCamera([make_object_frame()])

    captured_exposures = []
    original_capture = camera.capture
    camera.capture = lambda exposure_s: (captured_exposures.append(exposure_s), original_capture(exposure_s))[1]

    search = ObjectSearch(telescope=telescope, camera=camera, exposure_s=0.25)
    search.run()

    assert captured_exposures[0] == 0.25