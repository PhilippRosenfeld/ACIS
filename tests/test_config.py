import pytest
import yaml

from utils.configManager import load_config
#python -m pytest tests/test_config.py


def test_load_config_reads_yaml(tmp_path):
    path = tmp_path / 'cfg.yaml'
    path.write_text('meta:\n  metric: brenner\n', encoding='utf-8')
    assert load_config(str(path)) == {'meta': {'metric': 'brenner'}}


def test_load_config_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(str(tmp_path / 'missing.yaml'))


def test_load_config_invalid_yaml_raises(tmp_path):
    path = tmp_path / 'bad.yaml'
    path.write_text('a: [unclosed', encoding='utf-8')
    with pytest.raises(yaml.YAMLError):
        load_config(str(path))


def test_default_config_has_sections_used_by_main():
    cfg = load_config()
    for section in ('meta', 'autoexposure', 'autofocus', 'imagestacking',
                    'capture', 'color_correction', 'postprocessing'):
        assert section in cfg
    for key in ('n_frames', 'min_step_size', 'start_pos', 'initial_step_size',
                'debug_save'):
        assert key in cfg['autofocus']
    for key in ('enabled', 'region_size', 'avg_frames', 'feathering'):
        assert key in cfg['imagestacking']
