"""The printed board's measured square size is a required input of calibration."""
import json

import pytest
from click.testing import CliRunner

PROMPT_ANSWERS = ['--performer-name', 'X', '--performance-index', '1', '--n-cameras', '12', '--n-depth-cameras', 'all', '--primary-camera', 'config',
                  '--storage-batch-size', '30', '--buffer-slots', '64', '--use-h5', 'Yes', '--color-resolution', '1080p', '--color-fps', '30',
                  '--depth-resolution', '576p', '--depth-fps', '30', '--sony-id', 'None', '--calibration-pattern', 'charuco_6x4_a2']


def ask(*answers):
    from capture.session import ask_session_info
    return CliRunner().invoke(ask_session_info, PROMPT_ANSWERS + list(answers), standalone_mode=False)


def test_capture_prompt_requires_the_square_size_for_calibration():
    assert ask('--is-calibration', 'Yes', '--board-square-size-cm', 'None').exception is not None
    assert ask('--is-calibration', 'Yes', '--board-square-size-cm', '9,5').exception is not None
    result = ask('--is-calibration', 'Yes', '--board-square-size-cm', '10.5')
    assert result.exception is None
    assert result.return_value['board_square_size_cm'] == 10.5 and result.return_value['calibration_pattern'] == 'charuco_6x4_a2'
    result = ask('--is-calibration', 'No', '--board-square-size-cm', '-')
    assert result.exception is None and result.return_value['board_square_size_cm'] is None


def test_capture_prompt_checks_the_depth_camera_count():
    assert ask('--is-calibration', 'No', '--board-square-size-cm', 'None').return_value['num_depth_cameras'] == 12
    assert ask('--n-depth-cameras', '13', '--is-calibration', 'No', '--board-square-size-cm', 'None').exception is not None


def test_board_comes_from_the_session_or_an_override(tmp_path):
    from tasks.calibration import load_charuco_board, load_charuco_profile, load_session_board
    metadata = tmp_path / 'session_metadata.json'
    metadata.write_text(json.dumps(dict(calibration_pattern='charuco_6x4_a2', board_square_size_cm=None)))
    with pytest.raises(ValueError):
        load_session_board(metadata)
    assert load_session_board(metadata, 9.5) == ('charuco_6x4_a2', 9.5)
    metadata.write_text(json.dumps(dict(calibration_pattern='charuco_6x4_a2', board_square_size_cm=10.5)))
    assert load_session_board(metadata) == ('charuco_6x4_a2', 10.5)

    _, board_config = load_charuco_board('charuco_6x4_a2', 9.5)
    assert (board_config['squaresX'], board_config['squaresY']) == (4, 6)
    assert board_config['squareLength'] == pytest.approx(0.095)
    assert board_config['markerLength'] == pytest.approx(0.095 * 0.7368)
    assert load_charuco_profile('charuco_6x4_a2', 10.5)['square_size_override_cm'] == 10.5
