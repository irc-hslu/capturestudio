"""Staging a capture into the cache: after capture, while recording, and when a session is submitted."""
import filecmp
import multiprocessing as mp
import time

import numpy as np
import cv2

from conftest import RingBufferStub


def stage(capture, cache_path, **kwargs):
    from tasks.download import download_from_nas
    for name in capture.cams:
        download_from_nas(str(capture.path.parent), capture.path.name, name, str(cache_path), str(capture.path.parent), **kwargs)


def test_staging_keeps_frames_intact(capture, cache_root):
    from tasks.download import staged_marker
    for batch in (0, 1):
        for name in capture.cams:
            capture.write_batch(name, batch)
    capture.write_metadata()
    cache_path = cache_root / 'Captures_Local' / capture.path.parent.parent.name
    stage(capture, cache_path)

    cam01 = cache_path / 'orbbec' / 'cam01'
    assert len(list((cam01 / 'color').glob('*.jpg'))) == 6
    assert (cam01 / 'color' / '000000.jpg').read_bytes() == capture.jpegs[('001 (SNAAA)', '000000')]
    assert (cam01 / 'color' / '001000.jpg').read_bytes() == capture.jpegs[('001 (SNAAA)', '000066')]
    assert len(list((cam01 / 'depth').glob('*.png'))) == 6
    assert not (cache_path / 'orbbec' / 'cam03' / 'depth').exists()
    depth = cv2.imread(str(cam01 / 'depth' / '000000.png'), cv2.IMREAD_UNCHANGED)
    assert depth.dtype == np.uint16 and depth.shape == (24, 32)
    assert all(staged_marker(cache_path, name).exists() for name in capture.cams)
    assert (cam01 / 'parameters' / 'color_intri.npy').exists()
    assert not list(cache_path.rglob('*.tmp'))


def test_staging_resumes_and_forces(capture, cache_root):
    for name in capture.cams:
        capture.write_batch(name, 0)
    capture.write_metadata()
    cache_path = cache_root / 'Captures_Local' / capture.path.parent.parent.name
    stage(capture, cache_path)
    color = cache_path / 'orbbec' / 'cam01' / 'color'
    kept_mtime = (color / '000000.jpg').stat().st_mtime_ns
    (color / '000066.jpg').unlink()

    stage(capture, cache_path)
    assert (color / '000066.jpg').exists()
    assert (color / '000000.jpg').stat().st_mtime_ns == kept_mtime

    stage(capture, cache_path, force=True)
    assert (color / '000000.jpg').stat().st_mtime_ns != kept_mtime


def test_corrupt_first_frame_keeps_color_and_depth_paired(tmp_path):
    import h5py
    from tasks.download import stage_h5_batch
    with h5py.File(tmp_path / 'batch.h5', 'w') as hf:
        hf.create_dataset('color/000000', data=np.zeros(50, np.uint8))
        hf.create_dataset('color/000033', data=cv2.imencode('.jpg', np.full((8, 8, 3), 10, np.uint8))[1].ravel())
        hf.create_dataset('depth/000001', data=np.full((4, 4), 1000, np.uint16))
        hf.create_dataset('depth/000034', data=np.full((4, 4), 1000, np.uint16))
    cam = tmp_path / 'cam01'
    stage_h5_batch(tmp_path / 'batch.h5', cam)
    assert sorted(p.stem for p in (cam / 'color').glob('*.jpg')) == ['000033']
    assert sorted(p.stem for p in (cam / 'depth').glob('*.png')) == ['000034']


def test_live_staging_matches_post_capture_staging(capture, cache_root):
    from capture.setup import LiveStager
    from capture.session import SyncedSession
    live_root = SyncedSession.local_cache_path(capture.path)
    buffer, stop = RingBufferStub(), mp.Event()
    names = list(capture.cams)
    stagers = [LiveStager(capture.path, names[i::2], live_root, [buffer], stop, poll_interval=0.1) for i in range(2)]

    buffer.write_idx.value = buffer.num_slots
    for stager in stagers:
        stager.start()
    for name in names:
        capture.write_batch(name, 0)
    time.sleep(3)
    assert not any(live_root.rglob('*.jpg')), 'staging must pause while a camera buffer is filling up'

    buffer.write_idx.value = 0
    for batch in (1, 2):
        for name in names:
            capture.write_batch(name, batch)
    deadline = time.monotonic() + 30
    while len(list(live_root.rglob('*.jpg'))) < 9 * len(names) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert len(list(live_root.rglob('*.jpg'))) == 9 * len(names), 'frames must be staged while recording'

    capture.write_metadata()
    stop.set()
    for stager in stagers:
        stager.join(30)
    assert [stager.exitcode for stager in stagers] == [0, 0]

    reference = live_root.parent / 'reference'
    stage(capture, reference)
    for path in live_root.rglob('*'):
        if path.is_file():
            assert filecmp.cmp(path, reference / path.relative_to(live_root), shallow=False), path
    assert not list(live_root.rglob('*.tmp'))

    session = SyncedSession.from_capture(capture.path, session_name='Partner_Perf_1')
    session.download_from_nas()
    assert session.capturestudio_cache_path.name == 'Partner_Perf_1'
    assert (session.capturestudio_cache_path / 'orbbec' / 'cam01' / '.staged').exists()
    assert not live_root.exists()
    assert not session._pipeline.stages, 'adopted live staging must not queue staging again'
    assert session.link_outputs().resolve() == session.capturestudio_cache_path.resolve()


def test_interrupted_staging_is_staged_again(capture, cache_root):
    from capture.session import SyncedSession
    for name in capture.cams:
        capture.write_batch(name, 0)
    capture.write_metadata()
    session = SyncedSession.from_capture(capture.path, session_name='Interrupted_1')
    for name in capture.cams:
        partial = session.cam_dir(name) / 'color'
        partial.mkdir(parents=True)
        (partial / '000000.jpg').write_bytes(capture.jpegs[(name, '000000')])
    session.download_from_nas()
    assert session._pipeline.stages, 'cameras with frames but no completion marker must be staged again'


def test_view_shift_detects_a_moved_camera_and_ignores_an_unmoved_one():
    import cv2
    from utils.misc import estimate_view_shift_px
    rng = np.random.default_rng(0)
    scene = cv2.GaussianBlur((rng.random((560, 900)) * 255).astype(np.uint8), (5, 5), 0)  # (H, W)
    view = scene[40:520, 60:700]
    moved = scene[40:520, 90:730]
    assert estimate_view_shift_px(view, view.copy()) < 1.0
    assert abs(estimate_view_shift_px(view, moved) - 30.0) < 2.0


def test_calibration_utils_import():
    import utils.calib
    assert hasattr(utils.calib, 'CaliscopeReader')
