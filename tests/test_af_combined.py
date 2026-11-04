import numpy as np
import pytest

from mock_focuser import MockFocuser
from control.autofocus import AutoFocus
from control.autofocus_combined import (AutoFocusCombined, create_autofocus,
                                        stacking_metric)
#python -m pytest tests/test_af_combined.py

OPTIMUM = 6000
_TEXTURE = np.random.default_rng(0).standard_normal((100, 100))


class SyntheticFocusCamera:
    """Deterministic camera: a fixed noise texture whose amplitude follows
    a Gaussian focus curve around OPTIMUM. All implemented metrics increase
    monotonically with this amplitude."""

    def __init__(self, focuser, optimum=OPTIMUM, width=1500):
        self.focuser = focuser
        self.optimum = optimum
        self.width = width
        self.captures = 0

    def capture(self, exposure_s):
        self.captures += 1
        d = (self.focuser.get_position() - self.optimum) / self.width
        amp = 2000.0 * np.exp(-0.5 * d ** 2)
        return np.clip(20000 + amp * _TEXTURE, 0, 65535).astype(np.uint16)


class FlatCamera:
    def __init__(self):
        self.captures = 0

    def capture(self, exposure_s):
        self.captures += 1
        return np.full((100, 100), 1000, dtype=np.uint16)


def make_af(start_pos, camera=None, **kwargs):
    focuser = MockFocuser()
    camera = camera or SyntheticFocusCamera(focuser)
    params = dict(exposure=0.1, n_frames=1, min_step_size=20,
                  start_pos=start_pos, initial_step_size=1000, metric='brenner',
                  direction_metric='fft', hillclimb_metric='brenner')
    params.update(kwargs)
    return AutoFocusCombined(camera, focuser, **params), focuser, camera


# ---------------- construction ----------------

def test_defaults_fall_back_to_base_metric():
    af, _, _ = make_af(5000, metric='tenengrad',
                       direction_metric=None, hillclimb_metric=None)
    assert af.direction_metric == 'tenengrad'
    assert af.hillclimb_metric == 'tenengrad'


def test_is_autofocus_subclass():
    af, _, _ = make_af(5000)
    assert isinstance(af, AutoFocus)


# ---------------- metric switching ----------------

def test_sharpness_metric_for_restores_self_metric():
    af, _, camera = make_af(5000)
    frame = camera.capture(0.1)
    af._sharpness_metric_for(frame, 'fft')
    assert af.metric == 'brenner'


def test_sharpness_metric_for_restores_metric_on_error():
    af, _, camera = make_af(5000)
    frame = camera.capture(0.1)
    with pytest.raises(ValueError):
        af._sharpness_metric_for(frame, 'not_a_metric')
    assert af.metric == 'brenner'


def test_fft_metric_is_inverted_to_higher_is_sharper():
    af, focuser, camera = make_af(5000)
    focuser.move_to(OPTIMUM)
    sharp = af._sharpness_metric_for(camera.capture(0.1), 'fft')
    focuser.move_to(OPTIMUM + 4000)
    blurred = af._sharpness_metric_for(camera.capture(0.1), 'fft')
    assert sharp > blurred


@pytest.mark.parametrize('metric', ['laplacian', 'tenengrad', 'brenner', 'fft'])
def test_all_metrics_peak_at_focus(metric):
    af, focuser, camera = make_af(5000)
    focuser.move_to(OPTIMUM)
    at_focus = af._sharpness_metric_for(camera.capture(0.1), metric)
    focuser.move_to(OPTIMUM + 3000)
    off_focus = af._sharpness_metric_for(camera.capture(0.1), metric)
    assert at_focus > off_focus


def test_measure_sharpness_with_metric_moves_and_averages():
    af, focuser, camera = make_af(5000)
    value = af.measure_sharpness_with_metric(7000, 'brenner', n_frames=3)
    assert focuser.get_position() == 7000
    assert camera.captures == 3
    assert value > 0


def test_measure_sharpness_with_metric_uses_default_n_frames():
    af, _, camera = make_af(5000, n_frames=4)
    af.measure_sharpness_with_metric(7000, 'brenner')
    assert camera.captures == 4


# ---------------- direction test ----------------

def test_direction_test_points_up_below_optimum():
    af, _, _ = make_af(4000)
    direction, _ = af._direction_test_combined(4000, 1000)
    assert direction == 1


def test_direction_test_points_down_above_optimum():
    af, _, _ = make_af(8000)
    direction, _ = af._direction_test_combined(8000, 1000)
    assert direction == -1


def test_direction_test_plateau_returns_zero():
    focuser = MockFocuser()
    af = AutoFocusCombined(FlatCamera(), focuser, n_frames=1, min_step_size=10,
                           direction_metric='fft', hillclimb_metric='brenner')
    direction, step = af._direction_test_combined(5000, 100)
    assert direction == 0
    assert step == 100  # plateau detected immediately, step not halved


def test_direction_test_below_min_step_size_captures_nothing():
    camera = FlatCamera()
    af = AutoFocusCombined(camera, MockFocuser(), n_frames=1, min_step_size=100,
                           direction_metric='fft', hillclimb_metric='brenner')
    direction, step = af._direction_test_combined(5000, 50)
    assert direction == 0
    assert step == 50
    assert camera.captures == 0


# ---------------- strategy: which metric where ----------------

def test_direction_phase_uses_direction_metric_and_climb_uses_hillclimb(monkeypatch):
    af, _, _ = make_af(4000)
    calls = []
    original = af.measure_sharpness_with_metric

    def spy(position, metric_name, n_frames=None):
        calls.append(metric_name)
        return original(position, metric_name, n_frames)

    monkeypatch.setattr(af, 'measure_sharpness_with_metric', spy)
    af._direction_test_combined(4000, 1000)
    assert set(calls) == {'fft'}

    calls.clear()
    af.hill_climb_combined(4000, 1000)
    assert 'fft' in calls and 'brenner' in calls
    # the first measurement is the hill-climbing start value
    assert calls[0] == 'brenner'


# ---------------- hill climbing / run ----------------

@pytest.mark.parametrize('start,sign', [(3000, 1), (9000, -1)])
def test_first_hill_climb_move_goes_towards_optimum(monkeypatch, start, sign):
    af, _, _ = make_af(start)
    positions = []
    original = af.measure_sharpness_with_metric

    def spy(position, metric_name, n_frames=None):
        if metric_name == 'brenner':
            positions.append(position)
        return original(position, metric_name, n_frames)

    monkeypatch.setattr(af, 'measure_sharpness_with_metric', spy)
    af.hill_climb_combined(start, 1000)
    # positions[0], [1]: start value (before/after direction test), [2]: first move
    assert (positions[2] - start) * sign > 0


@pytest.mark.parametrize('start', [1000, 3000, 9000])
def test_run_converges_near_optimum(start):
    af, focuser, _ = make_af(start)
    pos = af.run()
    assert abs(pos - OPTIMUM) <= 300
    assert 0 <= pos <= focuser.max_step


def test_run_returns_final_position_and_leaves_focuser_there():
    af, focuser, _ = make_af(3000)
    pos = af.run()
    assert isinstance(pos, (int, np.integer))
    # hill_climb ends by evaluating neighbours, so the focuser may sit
    # one step away from the returned optimum, but never beyond the step size
    assert abs(focuser.get_position() - pos) <= af.initial_step_size


def test_hill_climb_respects_focuser_bounds():
    af, focuser, _ = make_af(100, camera=None, initial_step_size=500)
    focuser_cam = SyntheticFocusCamera(focuser, optimum=-2000, width=1500)
    af.camera = focuser_cam
    pos, _ = af.hill_climb_combined(100, 500)
    assert 0 <= pos <= focuser.max_step


def test_hill_climb_terminates_on_flat_camera():
    camera = FlatCamera()
    af = AutoFocusCombined(camera, MockFocuser(), n_frames=1, min_step_size=20,
                           start_pos=5000, initial_step_size=1000,
                           direction_metric='fft', hillclimb_metric='brenner')
    pos = af.run()
    assert 0 <= pos <= 10000
    assert camera.captures < 200


def test_run_creates_debug_dir_when_enabled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    af, _, _ = make_af(5000, debug_save=True)
    af.run()
    assert (tmp_path / 'af_debug').is_dir()


# ---------------- config selection ----------------

def test_create_autofocus_combined():
    focuser = MockFocuser()
    af = create_autofocus('combined', camera=SyntheticFocusCamera(focuser),
                          focuser=focuser, exposure=0.1, n_frames=1,
                          min_step_size=20, start_pos=5000,
                          initial_step_size=500, debug_save=False)
    assert isinstance(af, AutoFocusCombined)
    assert af.direction_metric == 'fft'
    assert af.hillclimb_metric == 'brenner'


@pytest.mark.parametrize('metric', ['laplacian', 'tenengrad', 'brenner', 'fft'])
def test_create_autofocus_plain_metrics(metric):
    focuser = MockFocuser()
    af = create_autofocus(metric, camera=SyntheticFocusCamera(focuser),
                          focuser=focuser, exposure=0.1, n_frames=1,
                          min_step_size=20, start_pos=5000,
                          initial_step_size=500, debug_save=False)
    assert type(af) is AutoFocus
    assert af.metric == metric


def test_create_autofocus_unknown_metric_fails_on_measurement():
    focuser = MockFocuser()
    af = create_autofocus('nope', camera=SyntheticFocusCamera(focuser),
                          focuser=focuser, exposure=0.1, n_frames=1,
                          min_step_size=20, start_pos=5000,
                          initial_step_size=500, debug_save=False)
    with pytest.raises(ValueError):
        af.measure_sharpness(5000)


@pytest.mark.parametrize('metric,expected', [
    ('combined', 'brenner'), ('brenner', 'brenner'), ('fft', 'fft'),
    ('laplacian', 'laplacian'), ('tenengrad', 'tenengrad'),
])
def test_stacking_metric(metric, expected):
    assert stacking_metric(metric) == expected


def test_default_config_metric_is_supported():
    from utils.configManager import load_config
    cfg = load_config()
    metric = cfg['meta']['metric']
    assert metric in ('laplacian', 'tenengrad', 'brenner', 'fft', 'combined')
