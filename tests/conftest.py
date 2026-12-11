"""
Shared fixtures for the feature tests: synthetic local captures in the layout the cameras write, and a stand-in for
the cameras' shared ring buffers. No cameras, GPU or network are needed.
"""
import json
import multiprocessing as mp
import os
import sys
import tempfile
from pathlib import Path

import cv2
import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

TEST_ROOT = Path(tempfile.mkdtemp(prefix='capturestudio-tests-'))
for variable in ('CAPTURESTUDIO_CACHE', 'RESULTS_ROOT', 'NAS', 'NAS_CACHE'):
    os.environ[variable] = str(TEST_ROOT / variable.lower())

DISTORTION = dict(k1=0, k2=0, k3=0, k4=0, k5=0, k6=0, p1=0, p2=0)


class RingBufferStub:
    """
    The counters of a camera's shared ring buffer, which is all the live stager looks at.

    Parameters
    ----------
    num_slots : int, optional
        Number of slots of the buffer.
    """

    def __init__(self, num_slots: int = 64):
        self.num_slots = num_slots
        self.write_idx = mp.Value('Q', 0, lock=False)
        self.read_idx = mp.Value('Q', 0, lock=False)


def camera_profile(has_depth: bool) -> dict:
    """
    Describe a small synthetic camera, as stored in a capture's session metadata.

    Parameters
    ----------
    has_depth : bool
        Whether the camera records depth.

    Returns
    -------
    dict
        The camera profile.
    """
    profile = dict(color=dict(fps=30, width=64, height=48, intrinsic=dict(fx=50, fy=50, cx=32, cy=24, width=64, height=48), distortion=DISTORTION))
    if has_depth:
        profile['depth'] = dict(fps=30, width=32, height=24, intrinsic=dict(fx=25, fy=25, cx=16, cy=12, width=32, height=24), distortion=DISTORTION)
    return profile


class SyntheticCapture:
    """
    A local capture folder in the layout the capture writes: one folder per camera with HDF5 batches, and a
    ``session_metadata.json``.

    Parameters
    ----------
    root : Path
        Folder that holds the capture, like ``out/Captures``.
    cams : dict
        Camera folder names, e.g. "001 (SNAAA)", mapped to whether the camera records depth.
    corrupt : set, optional
        (camera folder, batch, frame) triples whose color JPEG is written corrupt.
    """

    def __init__(self, root: Path, cams: dict, corrupt: set = frozenset()):
        self.path = root / 'l3_d2_c3_synced_@10_12_2026_10_00_00'
        self.cams = cams
        self.corrupt = corrupt
        self.jpegs = {}
        self.rng = np.random.default_rng(0)
        for name in cams:
            (self.path / name).mkdir(parents=True)

    def write_batch(self, name: str, batch: int, frames: int = 3):
        """
        Write one HDF5 batch of a camera atomically, the way the storage consumer does.

        Parameters
        ----------
        name : str
            Camera folder name.
        batch : int
            Batch index; timestamps are ``batch * 1000 + frame * 33``.
        frames : int, optional
            Frames per batch.
        """
        path = self.path / name / f'{batch * 1000:08d}-{batch * 1000 + (frames - 1) * 33:08d}.h5'
        tmp_path = path.with_name(f'.{path.name}.tmp')
        with h5py.File(tmp_path, 'w') as hf:
            for frame in range(frames):
                ts = str(batch * 1000 + frame * 33).zfill(6)
                jpeg = cv2.imencode('.jpg', self.rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))[1].ravel()  # (N,) uint8
                if (name, batch, frame) in self.corrupt:
                    jpeg = np.zeros(100, np.uint8)  # (100,) uint8
                hf.require_group('color').create_dataset(ts, data=jpeg)
                self.jpegs[(name, ts)] = jpeg.tobytes()
                if self.cams[name]:
                    hf.require_group('depth').create_dataset(ts, data=self.rng.integers(200, 5000, (24, 32), dtype=np.uint16))  # (H, W)
        os.replace(tmp_path, path)

    def write_metadata(self, **extra):
        """
        Write the capture's ``session_metadata.json``.

        Parameters
        ----------
        **extra
            Additional top-level entries, e.g. ``board_square_size_cm``.
        """
        profiles = {name.split('(')[1][:-1]: camera_profile(has_depth) for name, has_depth in self.cams.items()}
        metadata = dict(system=dict(color_fps=30, store_using_h5=True), session_metadata=dict(cam_profiles=profiles), **extra)
        (self.path / 'session_metadata.json').write_text(json.dumps(metadata))


@pytest.fixture(autouse=True)
def isolated_out(monkeypatch):
    """Point ``out/`` at the test run's temporary folder, so tests never write into the repository."""
    from utils.misc import PathUtils
    monkeypatch.setattr(PathUtils, 'out_path', classmethod(lambda cls: TEST_ROOT / 'out'))


@pytest.fixture
def cache_root() -> Path:
    """The CaptureStudio cache of the test run. It lives in a temporary folder, never in the configured cache."""
    from utils.misc import PathUtils
    root = PathUtils.capturestudio_cache_path()
    assert str(root).startswith(str(TEST_ROOT)), root
    return root


@pytest.fixture
def capture(tmp_path) -> SyntheticCapture:
    """A three-camera capture; camera 3 has no depth, and camera 1's first frame of batch 1 is corrupt."""
    return SyntheticCapture(tmp_path / 'Captures', {'001 (SNAAA)': True, '002 (SNBBB)': True, '003 (SNCCC)': False}, corrupt={('001 (SNAAA)', 1, 0)})
