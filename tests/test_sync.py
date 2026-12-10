"""Matching the cameras' frames into synchronized sets during capture."""
import io
import struct
import threading

import numpy as np


class Counter:
    value = 0


def make_sync(num_cameras: int = 3):
    from capture.setup import SyncProcess
    sync = object.__new__(SyncProcess)
    sync.cam_ids = list(range(num_cameras))
    sync.num_cameras = num_cameras
    sync.tolerance = 16
    sync.clusters, sync.unflushed_indices = [], []
    sync.max_clusters = 1000
    sync.cluster_format = '<QQI' + 'IQQ' * num_cameras
    sync.cluster_write_pos = Counter()
    sync.cluster_sl = [None] * 1000
    sync._file = io.BytesIO()
    sync.clusters_available = threading.Event()
    return sync


def test_frames_are_matched_into_complete_sets():
    sync, rng = make_sync(), np.random.default_rng(0)
    for frame in range(50):
        for cam in range(3):
            if cam == 2 and frame == 10:
                continue
            ts = 1000 + frame * 33 + int(rng.integers(-3, 4))
            cluster = sync._assign(cam, ts, frame - (1 if cam == 2 and frame > 10 else 0))
            if len(sync.clusters[cluster]['members']) == 3:
                sync._flush_cluster(cluster)
        sync._prune_flushed_prefix()
    assert sync.cluster_write_pos.value == 49
    assert sync.clusters_available.is_set()
    records = [struct.unpack(sync.cluster_format, sync.cluster_sl[i]) for i in range(49)]
    assert all(record[2] == 3 for record in records)


def test_a_camera_never_replaces_its_own_frame_in_a_set():
    sync = make_sync()
    sync._assign(0, 0, 0)
    sync._assign(1, 17, 0)
    sync._assign(0, 33, 1)
    assert all(len({member for member in cluster['members']}) == len(cluster['members']) for cluster in sync.clusters)
    assert any(cluster['members'].get(0) == (0, 0) for cluster in sync.clusters)


def test_a_camera_half_a_frame_out_of_phase_is_still_synchronized(tmp_path):
    from preprocessing.sync import synchronize_frames_for_session
    phases = {'cam01': 866, 'cam02': 854, 'cam04': 848}
    for cam, phase in phases.items():
        (tmp_path / 'orbbec' / cam / 'color').mkdir(parents=True)
        for frame in range(30):
            (tmp_path / 'orbbec' / cam / 'color' / f'{1_000_000 + phase + round(frame * 1000 / 30)}.jpg').touch()
    assert synchronize_frames_for_session(str(tmp_path), excel_file_path=None)
    kept = {cam: sorted(int(p.stem) for p in (tmp_path / 'orbbec' / cam / 'color').glob('*.jpg')) for cam in phases}
    assert all(len(stamps) == 30 for stamps in kept.values())
    assert all(max(stamps) - min(stamps) <= 1000 / 60 + 2 for stamps in zip(*kept.values()))
