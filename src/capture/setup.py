import json
import logging
import multiprocessing as mp
import multiprocessing.shared_memory
import os
import signal
import struct
import subprocess
import time
from bisect import bisect_right
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from multiprocessing import Process, Event
from multiprocessing.shared_memory import ShareableList
from pathlib import Path
from typing import Callable, Iterable, Union, List, Optional, Tuple

import cv2
import h5py
import numpy as np
import pytz

try:
    from synology_api.filestation import FileStation
except ImportError:
    FileStation = None
from tqdm import tqdm

from utils.filesystem import LocalFilesystem, IFilesystem
from utils.misc import PathUtils, log, env_get
from utils.sync import SyncUtils

try:
    import pyorbbecsdk as porb
except ImportError:
    log('PyORBBEC SDK not installed. Required for camera operations.', 'error')
    porb = None

# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(processName)s - %(message)s')
logging.getLogger('urllib3').setLevel(logging.WARNING)

FRAME_META_FORMAT = '<fIIII'
FRAME_META_SIZE = struct.calcsize(FRAME_META_FORMAT)


def _as_byte_view(data: object) -> memoryview:
    """
    Zero-copy byte view of an SDK frame buffer, so it can be written straight into shared memory.

    Parameters
    ----------
    data : object
        Anything exposing the buffer protocol, or a ``tobytes()`` method as a fallback.

    Returns
    -------
    memoryview
        A C-contiguous view with one-byte items.
    """
    try:
        view = memoryview(data)
    except TypeError:
        tobytes = getattr(data, 'tobytes', None)
        if not callable(tobytes):
            raise
        view = memoryview(tobytes())

    if not view.c_contiguous:
        return memoryview(view.tobytes())
    if view.format != 'B' or view.itemsize != 1:
        return view.cast('B')
    return view


def _unlink_stale_shm(name: str):
    stale = mp.shared_memory.SharedMemory(name=name)
    stale.close()
    stale.unlink()
    log(f'Removed stale shared memory {name!r} left behind by a capture that did not shut down cleanly', 'warning')


def _shareable_list(sequence: list, name: str) -> ShareableList:
    """
    Create a named ``ShareableList``, replacing a stale one left behind by a crashed capture.

    Parameters
    ----------
    sequence : list
        Initial content, which also fixes the size of every slot.
    name : str
        Shared memory name.

    Returns
    -------
    ShareableList
    """
    try:
        return ShareableList(sequence, name=name)
    except FileExistsError:
        _unlink_stale_shm(name)
        return ShareableList(sequence, name=name)


class SharedRingBuffer:
    """Single-producer/single-consumer ring buffer using shared memory."""

    def __init__(self, name: str, num_slots: int, slot_size: int, idx2ts_list: Optional[ShareableList] = None, frame_count: Optional[mp.Value] = None, meta_format: str = '<QQI', meta_size_bytes: int = 20, data_available: Optional[Event] = None, timestamps_available: Optional[Event] = None):
        self.name = name
        self.num_slots = num_slots
        self.slot_size = slot_size
        self.buffer_size = num_slots * (slot_size + meta_size_bytes)
        self.frame_count = frame_count
        self.meta_format = meta_format
        self.meta_size_bytes = meta_size_bytes
        try:
            self.shm = mp.shared_memory.SharedMemory(name=self.name, create=True, size=self.buffer_size)
        except FileExistsError:
            _unlink_stale_shm(self.name)
            self.shm = mp.shared_memory.SharedMemory(name=self.name, create=True, size=self.buffer_size)

        if idx2ts_list is not None:
            self.idx2ts_list = idx2ts_list
            self.idx2ts_list_len = len(self.idx2ts_list)
        else:
            self.idx2ts_list = None
            self.idx2ts_list_len = 0

        self.write_idx = mp.Value('Q', 0, lock=False)
        self.read_idx = mp.Value('Q', 0, lock=False)
        self.data_available = data_available if data_available is not None else Event()
        self.timestamps_available = timestamps_available

    def write_frame(self, data: bytes | bytearray | memoryview, color_timestamp: int = 0, depth_timestamp: int = 0) -> bool:
        return self.write_frame_parts((data,), color_timestamp, depth_timestamp)

    def write_frame_parts(self, parts: Iterable[bytes | bytearray | memoryview], color_timestamp: int = 0, depth_timestamp: int = 0) -> bool:
        if (self.write_idx.value - self.read_idx.value) >= self.num_slots:
            log(f"[{self.__class__.__name__}::write_frame_parts] Buffer overflow - dropping frame", 'warning')
            return False

        views = []
        data_len = 0
        for part in parts:
            view = _as_byte_view(part)
            views.append(view)
            data_len += view.nbytes

        if data_len > self.slot_size:
            log(f"[{self.__class__.__name__}::write_frame_parts] Frame exceeds shared-memory slot size - dropping frame", 'error')
            return False

        offset = self._slot_offset(self.write_idx.value)

        # Write timestamp for syncing
        if self.idx2ts_list is not None:
            self.idx2ts_list[self.write_idx.value % self.idx2ts_list_len] = color_timestamp

        # Write data
        metadata = struct.pack(self.meta_format, color_timestamp, depth_timestamp, data_len)
        self.shm.buf[offset:offset + self.meta_size_bytes] = metadata
        data_offset = offset + self.meta_size_bytes
        for view in views:
            self.shm.buf[data_offset:data_offset + view.nbytes] = view
            data_offset += view.nbytes
        self.write_idx.value += 1
        if self.frame_count is not None:
            self.frame_count.value += 1
        self.data_available.set()
        if self.timestamps_available is not None:
            self.timestamps_available.set()
        return True

    def _slot_offset(self, idx: int) -> int:
        return (idx % self.num_slots) * (self.slot_size + self.meta_size_bytes)

    def _read_slot(self, idx: int) -> Tuple[bytes, int, int]:
        """
        Copy the frame at a write index out of shared memory, without moving the read index.

        Parameters
        ----------
        idx : int
            Write index of the frame.

        Returns
        -------
        Tuple[bytes, int, int]
            The frame data, its color timestamp and its depth timestamp.
        """
        offset = self._slot_offset(idx)
        color_timestamp, depth_timestamp, data_len = struct.unpack(self.meta_format, self.shm.buf[offset:offset + self.meta_size_bytes])
        if data_len > self.slot_size:
            raise RuntimeError(f"Corrupt frame length {data_len} in shared-memory buffer {self.name!r}")
        data = bytes(self.shm.buf[offset + self.meta_size_bytes:offset + self.meta_size_bytes + data_len])
        return data, color_timestamp, depth_timestamp

    def read_frame(self):
        if self.read_idx.value >= self.write_idx.value:
            return None, None, None
        frame = self._read_slot(self.read_idx.value)
        self.read_idx.value += 1
        return frame

    def read_frame_at_index(self, idx: int):
        write_idx = self.write_idx.value
        if idx < max(0, write_idx - self.num_slots) or idx >= write_idx:
            return None, None, None
        return self._read_slot(idx)

    def close(self):
        self.shm.close()


class SharedRingBufferNas(SharedRingBuffer):
    def __init__(self, name: str, num_slots: int = 8_192, slot_size: int = 1_024, meta_format: str = '<I', meta_size_bytes: int = 4, delimiter: str = ';', data_available: Optional[Event] = None):
        super().__init__(
            name=name,
            num_slots=num_slots,
            slot_size=slot_size,
            meta_format=meta_format,
            meta_size_bytes=meta_size_bytes,
            data_available=data_available,
        )
        self.delimiter = delimiter

    def write_frame(self, *paths: str) -> bool:
        if (self.write_idx.value - self.read_idx.value) >= self.num_slots:
            log(f"[{self.__class__.__name__}::write_frame] Buffer overflow - dropping frame", 'error')
            return False

        offset = self._slot_offset(self.write_idx.value)
        data = self.delimiter.join([str(p) for p in paths]).encode('utf-8')
        if len(data) > self.slot_size:
            log(f"[{self.__class__.__name__}::write_frame] NAS paths exceed shared-memory slot size", 'error')
            return False
        metadata = struct.pack(self.meta_format, len(data))
        self.shm.buf[offset:offset + self.meta_size_bytes] = metadata
        self.shm.buf[offset + self.meta_size_bytes:offset + self.meta_size_bytes + len(data)] = data
        self.write_idx.value += 1
        self.data_available.set()
        return True

    def read_frame(self):
        if self.read_idx.value >= self.write_idx.value:
            return None

        offset = self._slot_offset(self.read_idx.value)
        metadata = self.shm.buf[offset:offset + self.meta_size_bytes]
        data_len, = struct.unpack(self.meta_format, metadata)
        if data_len > self.slot_size:
            raise RuntimeError(f"Corrupt path length {data_len} in shared-memory buffer {self.name!r}")
        data = tuple(bytes(self.shm.buf[offset + self.meta_size_bytes:offset + self.meta_size_bytes + data_len]).decode('utf-8').split(self.delimiter))
        self.read_idx.value += 1
        return data

    def close(self):
        self.shm.close()


class NASUploader(Process):
    def __init__(self, buffers: List[SharedRingBufferNas], local_root: str, nas_root: str, experiment_name: str, cam_names: List[str], store_using_h5: bool, termination_event: Event):
        super().__init__(daemon=True)
        self.buffers = buffers
        self.local_root = local_root
        self.experiment_name = experiment_name
        self.cam_names = cam_names
        self.store_using_h5 = store_using_h5
        self.nas_root = str(nas_root)
        self.nas_fs = None
        if Path(nas_root).exists():
            self.nas_root = str(os.path.join(nas_root, experiment_name))
            self.nas_fs = LocalFilesystem(Path(self.nas_root))
        self.termination_event = termination_event

    def _poll(self) -> int:
        n_processed = 0
        for buffer in self.buffers:
            file_paths = buffer.read_frame()
            if file_paths is None or self.nas_fs is None:
                continue
            if isinstance(self.nas_fs, LocalFilesystem):
                # Copy file to NAS
                for file_path in file_paths:
                    self.nas_fs.store(file_path, file_path.replace(self.local_root, self.nas_root))
            elif isinstance(self.nas_fs, FileStation):
                for file_path in file_paths:
                    # Upload file to NAS using Synology API
                    nas_folder = file_path.replace(self.local_root, self.nas_root).replace('\\', '/').replace(file_path.split('/')[-1], '')
                    # print(f"Uploading {file_path} to NAS {nas_folder}")
                    self.nas_fs.upload_file(nas_folder, file_path, overwrite=False, create_parents=False, progress_bar=False)
                    # # Upload file to NAS using Synology API
                    # self.nas_fs.upload_file(file_path.replace(self.local_root, self.nas_root), file_path, overwrite=False, create_parents=False, progress_bar=False)
            n_processed += 1
        return n_processed

    # noinspection PyUnboundLocalVariable
    def run(self):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        # Create connection to NAS
        try:
            if isinstance(self.nas_fs, LocalFilesystem):
                log(f"[{self.__class__.__name__}::run] Connected to NAS attached locally at: \"{self.nas_fs.get_root()}\"", 'info')
                if not self.store_using_h5:
                    self.nas_fs.mkdir(self.nas_fs.get_root() / 'raw_color', parents=True)
                    self.nas_fs.mkdir(self.nas_fs.get_root() / 'raw_depth', parents=True)
                for cam_name in self.cam_names:
                    if self.store_using_h5:
                        self.nas_fs.mkdir(self.nas_fs.get_root() / cam_name)
                    else:
                        self.nas_fs.mkdir(self.nas_fs.get_root() / 'raw_color' / cam_name)
                        self.nas_fs.mkdir(self.nas_fs.get_root() / 'raw_depth' / cam_name)
            else:
                # noinspection PyCallingNonCallable
                self.nas_fs = FileStation(
                    env_get('SYNO_IP', '192.168.1.200'),
                    port=env_get('SYNO_PORT', '5000'),
                    username=env_get('SYNO_USERNAME', 'username'),
                    password=env_get('SYNO_PASSWORD', 'password'),
                    secure=False,
                    cert_verify=False,
                    dsm_version=7,
                    debug=False,
                    otp_code=None,
                    interactive_output=False,
                )
                self.nas_fs.create_folder(self.nas_root, self.experiment_name)
                self.nas_root = self.nas_root + '/' + self.experiment_name
                self.nas_fs.create_folder(self.nas_root, 'raw_color')
                self.nas_fs.create_folder(self.nas_root, 'raw_depth')
                for cam_name in self.cam_names:
                    if self.store_using_h5:
                        self.nas_fs.create_folder(self.nas_root, cam_name)
                    else:
                        self.nas_fs.create_folder(f'{self.nas_root}/raw_color', cam_name)
                        self.nas_fs.create_folder(f'{self.nas_root}/raw_depth', cam_name)
                log(f"[{self.__class__.__name__}::run] Connected to NAS at: \"{self.nas_root}\"", 'info')
        except Exception as e:
            log(f"[{self.__class__.__name__}::run] Failed to connect to NAS: {e}", 'error')
            os._exit(-1)

        while True:
            data_available = self.buffers[0].data_available
            data_available.clear()
            n_polled = self._poll()
            remaining_frames = sum(buf.write_idx.value - buf.read_idx.value for buf in self.buffers)
            if self.termination_event.is_set():
                if remaining_frames == 0:
                    break
            if n_polled == 0:
                data_available.wait(timeout=0.1)
            # try:
            # except Exception as e:
            #     # Handle errors (e.g., log the error, retry the transfer)
            #     log(f"[{self.__class__.__name__}::run] Failed uploading to NAS: {e}", 'error')


class SyncProcess(Process):
    """
    Groups per-camera timestamps into clusters of frames that were captured together.

    Every complete cluster (one frame from every camera) is appended to ``multi_sync.info`` and published to a shared
    list that the live monitor reads. Incomplete clusters are written to the file only once a later cluster completes
    or the capture stops.

    Parameters
    ----------
    buffers : List[SharedRingBuffer]
        Camera ring buffers. Each one must carry an ``idx2ts_list``.
    file_path : Path
        Where the binary cluster records are written.
    termination_event : Event
        Set by the capture system once all producers have stopped.
    timestamps_available : Event, optional
        Set by the producers whenever a new frame lands in any buffer.
    clusters_available : Event, optional
        Set by this process whenever a complete cluster is published.
    fps : float, optional
        Capture frame rate, which sets the default tolerance.
    tolerance : float, optional
        Largest timestamp spread (in camera timestamp units, i.e. ms) between the frames of one cluster. Defaults to half
        a frame period plus a small margin, the same as the offline synchronization (see SyncUtils.frame_tolerance_ms).
    """

    def __init__(self, buffers: List[SharedRingBuffer], file_path: Path, termination_event: Event, timestamps_available: Optional[Event] = None, clusters_available: Optional[Event] = None, fps: float = 30, tolerance: Optional[float] = None):
        assert all(hasattr(buf, 'idx2ts_list') and isinstance(buf.idx2ts_list, ShareableList) for buf in buffers), "All buffers must have an initialized idx2ts_list."
        super().__init__(daemon=True)

        self.idx2ts_lists = [buf.idx2ts_list for buf in buffers]
        self.cam_ids = list(range(len(buffers)))
        self.write_pos_list = [buf.write_idx for buf in buffers]
        self.termination_event = termination_event
        self.timestamps_available = timestamps_available if timestamps_available is not None else Event()
        self.clusters_available = clusters_available if clusters_available is not None else Event()
        self.tolerance = tolerance if tolerance is not None else SyncUtils.frame_tolerance_ms(fps)
        self.file_fpath = file_path
        self._file = None

        self.num_cameras = len(self.cam_ids)
        self.cluster_format = '<QQI' + 'IQQ' * self.num_cameras
        self.record_size = struct.calcsize(self.cluster_format)
        self.max_clusters = len(self.idx2ts_lists[0])

        self.cluster_sl = _shareable_list([b'\x00' * self.record_size] * self.max_clusters, name="sync_clusters")
        self.cluster_write_pos = mp.Value('I', 0, lock=False)

        self.clusters = []
        self.unflushed_indices = []

    def sig_handler(self, signum, frame):
        if signum in (signal.SIGTERM, signal.SIGINT):
            self.termination_event.set()

    def _flush_cluster(self, idx: int):
        for u in [u for u in self.unflushed_indices if u < idx]:
            self._write_cluster(u)
        self._write_cluster(idx)

    # noinspection PyTypeChecker
    def _write_cluster(self, idx: int):
        cl = self.clusters[idx]
        members = cl["members"]
        record = [cl["min_ts"], cl["max_ts"], len(members)]
        for cam in self.cam_ids:
            record += [cam, *members[cam]] if cam in members else [cam, 0, 0]
        packed = struct.pack(self.cluster_format, *record)

        self._file.write(packed)
        if len(members) == self.num_cameras:
            pos = self.cluster_write_pos.value
            self.cluster_sl[pos % self.max_clusters] = packed
            self.cluster_write_pos.value = pos + 1
            self.clusters_available.set()

        cl["flushed"] = True
        if idx in self.unflushed_indices:
            self.unflushed_indices.remove(idx)

    def _insert_unflushed(self, idx: int):
        self.unflushed_indices.insert(bisect_right(self.unflushed_indices, idx), idx)

    def _prune_flushed_prefix(self):
        prune_count = 0
        while prune_count < len(self.clusters) and self.clusters[prune_count]["flushed"]:
            prune_count += 1
        if prune_count:
            del self.clusters[:prune_count]
            self.unflushed_indices = [idx - prune_count for idx in self.unflushed_indices]

    def _fits(self, cl: dict, ts: int) -> bool:
        return max(cl["max_ts"], ts) - min(cl["min_ts"], ts) <= self.tolerance

    @staticmethod
    def _join(cl: dict, cam_id: int, ts: int, idx: int):
        cl["members"][cam_id] = (ts, idx)
        cl["min_ts"] = min(cl["min_ts"], ts)
        cl["max_ts"] = max(cl["max_ts"], ts)

    def _assign(self, cam_id: int, ts: int, idx: int) -> int:
        """
        Put one camera timestamp into a cluster.

        Parameters
        ----------
        cam_id : int
            Index of the camera buffer the timestamp came from.
        ts : int
            Color timestamp of the frame.
        idx : int
            Write index of the frame inside the camera's ring buffer.

        Returns
        -------
        int
            Index (into ``self.clusters``) of the cluster the timestamp ended up in.
        """
        new_cl = {"min_ts": ts, "max_ts": ts, "members": {cam_id: (ts, idx)}, "flushed": False}
        if not self.clusters or ts > self.clusters[-1]["max_ts"] + self.tolerance:
            self.clusters.append(new_cl)
            self._insert_unflushed(len(self.clusters) - 1)
            return len(self.clusters) - 1

        last_idx = len(self.clusters) - 1
        if cam_id not in self.clusters[last_idx]['members'] and self._fits(self.clusters[last_idx], ts):
            self._join(self.clusters[last_idx], cam_id, ts, idx)
            return last_idx

        for back_idx in range(last_idx - 1, -1, -1):
            cl = self.clusters[back_idx]
            if cam_id not in cl["members"] and self._fits(cl, ts):
                self._join(cl, cam_id, ts, idx)
                return back_idx

        insert_i = bisect_right([cl["min_ts"] for cl in self.clusters], ts)
        self.clusters.insert(insert_i, new_cl)
        self.unflushed_indices = [u + 1 if u >= insert_i else u for u in self.unflushed_indices]
        self._insert_unflushed(insert_i)
        return insert_i

    def run(self):
        signal.signal(signal.SIGTERM, self.sig_handler)
        signal.signal(signal.SIGINT, self.sig_handler)

        processed = [0] * self.num_cameras
        Path(self.file_fpath).parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.file_fpath, "wb")

        try:
            while True:
                self.timestamps_available.clear()
                any_new = False
                for cam_id, sl in enumerate(self.idx2ts_lists):
                    wp = self.write_pos_list[cam_id].value
                    if wp - processed[cam_id] > len(sl):
                        log(f"Sync timestamp backlog exceeded capacity for camera {cam_id}; skipping {wp - processed[cam_id] - len(sl)} timestamps", 'error')
                        processed[cam_id] = wp - len(sl)
                    while processed[cam_id] < wp:
                        idx = processed[cam_id]
                        processed[cam_id] += 1
                        any_new = True
                        cl_idx = self._assign(cam_id, sl[idx % len(sl)], idx)
                        if len(self.clusters[cl_idx]["members"]) == self.num_cameras:
                            self._flush_cluster(cl_idx)

                self._prune_flushed_prefix()

                if self.termination_event.is_set() and all(processed[cam_id] >= self.write_pos_list[cam_id].value for cam_id in self.cam_ids):
                    break

                if not any_new:
                    self.timestamps_available.wait(timeout=0.1)
        except Exception as e:
            log(f"Sync process failed: {e}", "critical")
        finally:
            for cl_idx in list(self.unflushed_indices):
                self._flush_cluster(cl_idx)
            self._file.close()
            self.cluster_sl.shm.close()


def put_label(image: np.ndarray, text: str, origin: Tuple[int, int], color: Tuple[int, int, int], scale: float = 1.0) -> None:
    """
    Write a readable label on a busy image: colored text on a filled dark box, which is about three times cheaper to
    draw than an outlined text.

    Parameters
    ----------
    image : np.ndarray
        The image, of shape (H, W, 3). Drawn on in place.
    text : str
        The label.
    origin : Tuple[int, int]
        Bottom-left corner of the text.
    color : Tuple[int, int, int]
        BGR color of the text.
    scale : float, optional
        Font scale.
    """
    (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = origin
    cv2.rectangle(image, (x - 6, y - text_h - 8), (x + text_w + 6, y + baseline), (0, 0, 0), -1)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def tile_origin(slot: int, grid_cols: int, tile_size: tuple) -> Tuple[int, int]:
    """
    Top-left pixel of a tile in the preview grid.

    Parameters
    ----------
    slot : int
        Grid slot of the tile, counted row by row.
    grid_cols : int
        Number of tile columns.
    tile_size : tuple
        Width and height of one tile.

    Returns
    -------
    Tuple[int, int]
        x and y of the tile's top-left corner.
    """
    row, col = divmod(int(slot), grid_cols)
    return col * tile_size[0], row * tile_size[1]


class LiveBoardDetector:
    """
    Live ChArUco feedback for calibration captures. The board is detected in one camera at a time on a single
    background thread, so the preview never waits for it, and every camera is revisited at most every
    ``min_interval`` seconds. The latest corners of every camera are kept, together with the parts of its view the board
    has covered so far, which tells the operator where the board still needs to go.

    Parameters
    ----------
    calibration_pattern : str
        Pattern folder in ``resources/calibration_patterns``, e.g. "charuco_6x4_a2". Only its layout matters here: corner
        detection does not depend on the printed size.
    num_cams : int
        Number of cameras.
    min_interval : float, optional
        Minimum number of seconds between two detections in the same camera.
    coverage_grid : tuple, optional
        Columns and rows of the grid the coverage is counted on.
    """

    def __init__(self, calibration_pattern: str, num_cams: int, min_interval: float = 0.4, coverage_grid: tuple = (8, 6)):
        from tasks.calibration import load_charuco_board
        self.detector = cv2.aruco.CharucoDetector(load_charuco_board(calibration_pattern, square_size_cm=1.0)[0])
        self.min_interval = min_interval
        self.coverage_grid = coverage_grid
        self.corners: List[Optional[np.ndarray]] = [None] * num_cams
        self.detected_at = [0.0] * num_cams
        self.coverage = np.zeros((num_cams, coverage_grid[1], coverage_grid[0]), dtype=bool)  # (num_cams, rows, cols)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='board')
        self._job = None
        self._next_cam = 0

    def detect(self, color_jpeg: Optional[bytes]) -> Optional[np.ndarray]:
        """
        Detect the board's corners in a full-resolution color frame. Small markers vanish in downscaled frames, so the
        JPEG is decoded at full resolution, in grayscale.

        Parameters
        ----------
        color_jpeg : bytes, optional
            The camera's JPEG frame.

        Returns
        -------
        Optional[np.ndarray]
            Corner positions normalized to [0, 1], of shape (N, 2), or None if the board is not visible.
        """
        if color_jpeg is None:
            return None
        gray = cv2.imdecode(np.frombuffer(color_jpeg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)  # (H, W)
        if gray is None:
            return None
        corners, ids, _, _ = self.detector.detectBoard(gray)
        if ids is None or len(ids) == 0:
            return None
        return corners.reshape(-1, 2) / np.array([gray.shape[1], gray.shape[0]], dtype=np.float32)  # (N, 2)

    def update(self, frames: List[Tuple[int, int]], read_color: Callable[[int, int], Optional[bytes]]) -> None:
        """
        Collect a finished detection and start the next one, if the detection thread is idle. Never blocks.

        Parameters
        ----------
        frames : List[Tuple[int, int]]
            Camera index and ring-buffer index of the frames just shown.
        read_color : Callable[[int, int], Optional[bytes]]
            Reads the JPEG of a camera's frame from its ring buffer.
        """
        if self._job is not None:
            if not self._job.done():
                return
            job, self._job = self._job, None
            try:
                cam_idx, corners = job.result()
            except Exception as e:
                log(f'[{self.__class__.__name__}] Board detection failed: {e}', 'warning')
                return
            self.corners[cam_idx] = corners
            self.detected_at[cam_idx] = time.monotonic()
            if corners is not None:
                cols, rows = self.coverage_grid
                cells = np.clip((corners * np.array([cols, rows])).astype(int), 0, [cols - 1, rows - 1])  # (N, 2)
                self.coverage[cam_idx, cells[:, 1], cells[:, 0]] = True
        now = time.monotonic()
        for _ in range(len(frames)):
            cam_idx, buffer_idx = frames[self._next_cam % len(frames)]
            self._next_cam += 1
            if now - self.detected_at[cam_idx] >= self.min_interval:
                self._job = self._pool.submit(lambda c=cam_idx, b=buffer_idx: (c, self.detect(read_color(c, b))))
                return

    def draw(self, image: np.ndarray, slots: np.ndarray, grid_cols: int, tile_size: tuple) -> np.ndarray:
        """
        Draw the latest corners of every camera onto its tile, with the corner count and the covered share of its view.

        Parameters
        ----------
        image : np.ndarray
            The preview grid, of shape (rows * tile_h, cols * tile_w, 3). Drawn on in place.
        slots : np.ndarray
            Grid slot of every camera.
        grid_cols : int
            Number of tile columns.
        tile_size : tuple
            Width and height of one tile.

        Returns
        -------
        np.ndarray
            The same image.
        """
        tile_w, tile_h = tile_size
        now = time.monotonic()
        for cam_idx, corners in enumerate(self.corners):
            x, y = tile_origin(slots[cam_idx], grid_cols, tile_size)
            visible = corners is not None and now - self.detected_at[cam_idx] < 1.0
            if visible:
                for u, v in corners:
                    cv2.circle(image, (int(x + u * tile_w), int(y + v * tile_h)), 5, (0, 255, 255), -1, cv2.LINE_AA)
            label = f'board: {len(corners)} corners' if visible else 'board: not seen'
            label += f' | view covered: {self.coverage[cam_idx].mean():.0%}'
            put_label(image, label, (x + 12, y + 76), (0, 255, 255) if visible else (200, 200, 200))
        return image

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class MonitorProcess(Process):
    """
    Live preview of the latest synchronized frame cluster, also recorded to ``monitor.mp4``.

    The process sleeps until the sync process publishes a complete cluster, so a preview frame is shown as soon as all
    cameras have delivered. Tiles are rendered in parallel threads: color is decoded straight at preview size (JPEG DCT
    scaling) and depth is downsampled before it is color-mapped. Every tile shows its camera's live frame rate, and
    when no complete cluster arrives the preview names the cameras that deliver nothing, e.g. because of a sync cable.

    Parameters
    ----------
    buffers : List[SharedRingBuffer]
        Camera ring buffers, in the same order the sync process uses.
    sync_list : ShareableList
        Complete cluster records published by the sync process.
    sync_list_head : mp.Value
        Number of cluster records published so far.
    video_fpath : Path
        Where the monitor recording is written.
    termination_event : Event
        Stops the monitor when set.
    clusters_available : Event
        Set by the sync process whenever a new cluster is published.
    fps : int, optional
        Frame rate of the monitor recording.
    color_resolution : tuple, optional
        Width and height of the captured color frames.
    physical_indices : List[int], optional
        Physical index of the camera behind every buffer. Tiles are labelled with it and laid out in its order.
    calibration_pattern : str, optional
        For calibration captures, the board's pattern folder in ``resources/calibration_patterns``. The board is then
        detected live and drawn on every tile, see :class:`LiveBoardDetector`.
    window_name : str, optional
        Title of the OpenCV window.
    fullscreen : bool, optional
        Whether to open the window in fullscreen mode.
    """

    def __init__(self, buffers: List[SharedRingBuffer], sync_list: ShareableList, sync_list_head: mp.Value, video_fpath: Path, termination_event: Event, clusters_available: Event, fps: int = 30, color_resolution: tuple = (1920, 1080), physical_indices: Optional[List[int]] = None, calibration_pattern: Optional[str] = None, window_name: str = 'CaptureStudio', fullscreen: bool = False):
        super().__init__(daemon=True)
        self.buffers = buffers
        self.sync_list = sync_list
        self.sync_list_head = sync_list_head
        self.video_fpath = video_fpath
        self.termination_event = termination_event
        self.clusters_available = clusters_available
        self.fps = fps
        self.color_resolution = color_resolution
        self.physical_indices = physical_indices if physical_indices is not None else list(range(1, len(buffers) + 1))
        self.calibration_pattern = calibration_pattern
        self.window_name = window_name
        self.fullscreen = fullscreen

    def sig_handler(self, signum, frame):
        if signum in [signal.SIGTERM, signal.SIGINT]:
            self.terminate()
            # noinspection PyProtectedMember
            os._exit(0)

    def terminate(self):
        if not self.termination_event.is_set():
            self.termination_event.set()
            time.sleep(0.1)
        cv2.destroyAllWindows()

    def _create_cv_window(self) -> Tuple[int, int]:
        from screeninfo import get_monitors
        rightmost = max(get_monitors(), key=lambda m: m.x + m.width)
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.moveWindow(self.window_name, rightmost.x, rightmost.y)
        if self.fullscreen:
            cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow(self.window_name, rightmost.width, rightmost.height)
        return rightmost.width, rightmost.height

    def _camera_rates(self, last_counts: List[int], elapsed: float) -> List[float]:
        """
        Frame rate of every camera since the last call, from the write counters of their ring buffers.

        Parameters
        ----------
        last_counts : List[int]
            Write counters at the last call, updated in place.
        elapsed : float
            Seconds since the last call.

        Returns
        -------
        List[float]
            Frames per second of every camera.
        """
        rates = []
        for i, buffer in enumerate(self.buffers):
            count = buffer.write_idx.value
            rates.append((count - last_counts[i]) / max(elapsed, 1e-6))
            last_counts[i] = count
        return rates

    @staticmethod
    def _draw_status(grid_image: np.ndarray, rates: List[float], physical_indices: List[int], grid_cols: int, tile_size: tuple, synced: bool) -> np.ndarray:
        """
        Label every tile with its camera's frame rate, and flag cameras that deliver nothing.

        Parameters
        ----------
        grid_image : np.ndarray
            The preview grid, of shape (rows * tile_h, cols * tile_w, 3).
        rates : List[float]
            Frames per second of every camera.
        physical_indices : List[int]
            Physical index of every camera.
        grid_cols : int
            Number of tile columns.
        tile_size : tuple
            Width and height of one tile.
        synced : bool
            Whether complete clusters are arriving. If not, the preview is dimmed and the silent cameras are named.

        Returns
        -------
        np.ndarray
            A labelled copy of the grid.
        """
        tile_w, tile_h = tile_size
        image = grid_image.copy() if synced else (grid_image // 3)
        slots = np.argsort(np.argsort(physical_indices))
        for cam_idx, rate in enumerate(rates):
            x, y = tile_origin(slots[cam_idx], grid_cols, tile_size)
            silent = rate < 1.0
            color = (0, 0, 255) if silent else (0, 255, 0)
            label = f'{physical_indices[cam_idx]}: no frames' if silent else f'{physical_indices[cam_idx]}: {rate:.0f} fps'
            put_label(image, label, (x + 12, y + 36), color)
            if silent:
                cv2.rectangle(image, (x + 2, y + 2), (x + tile_w - 3, y + tile_h - 3), color, 4)
        if not synced:
            silent_cams = [str(physical_indices[i]) for i, rate in enumerate(rates) if rate < 1.0]
            message = f'Waiting for camera(s) {", ".join(silent_cams)}: check sync cables and the primary camera' if silent_cams else 'Cameras deliver frames but they do not match in time'
            cv2.putText(image, message, (24, image.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3, cv2.LINE_AA)
        return image

    @staticmethod
    def _jpeg_decode_flag(color_resolution: tuple, tile_size: tuple) -> int:
        """
        Pick the strongest JPEG downscale that still covers a preview tile.

        Parameters
        ----------
        color_resolution : tuple
            Width and height of the captured color frames.
        tile_size : tuple
            Width and height of one preview tile.

        Returns
        -------
        int
            An ``cv2.IMREAD_*`` flag for ``cv2.imdecode``.
        """
        for factor, flag in ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4), (2, cv2.IMREAD_REDUCED_COLOR_2)):
            if color_resolution[0] // factor >= tile_size[0] and color_resolution[1] // factor >= tile_size[1]:
                return flag
        return cv2.IMREAD_COLOR

    def _read_color(self, cam_idx: int, buffer_idx: int) -> Optional[bytes]:
        """
        JPEG bytes of a camera's frame, or None if the ring buffer has already overwritten it.

        Parameters
        ----------
        cam_idx : int
            Index of the camera buffer.
        buffer_idx : int
            Write index of the frame inside the camera's ring buffer.

        Returns
        -------
        Optional[bytes]
            The color frame as captured.
        """
        data = self.buffers[cam_idx].read_frame_at_index(buffer_idx)[0]
        if data is None:
            return None
        color_data_len = struct.unpack(FRAME_META_FORMAT, data[:FRAME_META_SIZE])[3]
        return data[FRAME_META_SIZE:FRAME_META_SIZE + color_data_len]

    def _render_tile(self, cam_idx: int, buffer_idx: int, tile_size: tuple, decode_flag: int) -> Optional[np.ndarray]:
        """
        Render one camera's preview tile: its color frame with the depth frame overlaid in the bottom-right quarter.

        Parameters
        ----------
        cam_idx : int
            Index of the camera buffer.
        buffer_idx : int
            Write index of the frame inside the camera's ring buffer.
        tile_size : tuple
            Width and height of the tile.
        decode_flag : int
            ``cv2.imdecode`` flag, see :meth:`_jpeg_decode_flag`.

        Returns
        -------
        Optional[np.ndarray]
            The tile, of shape (tile_h, tile_w, 3), or None if the frame is gone or broken.
        """
        data = self.buffers[cam_idx].read_frame_at_index(buffer_idx)[0]
        if data is None:
            return None
        _, depth_width, depth_height, color_data_len, depth_data_len = struct.unpack(FRAME_META_FORMAT, data[:FRAME_META_SIZE])
        color_frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8, count=color_data_len, offset=FRAME_META_SIZE), decode_flag)
        if color_frame is None:
            log(f"Monitor received an invalid color frame for camera {cam_idx}", 'warning')
            return None
        tile = cv2.resize(color_frame, tile_size, interpolation=cv2.INTER_LINEAR)  # (tile_h, tile_w, 3)

        if depth_data_len > 0 and depth_width > 1 and depth_height > 1:
            overlay_w, overlay_h = tile_size[0] // 2, tile_size[1] // 2
            depth = np.frombuffer(data, dtype=np.uint16, count=depth_width * depth_height, offset=FRAME_META_SIZE + color_data_len).reshape((depth_height, depth_width))
            depth = cv2.resize(depth, (overlay_w, overlay_h), interpolation=cv2.INTER_NEAREST)  # (overlay_h, overlay_w)
            depth = cv2.convertScaleAbs(np.clip(depth, 200, 5_000) - 200, alpha=255 / (5_000 - 200))
            tile[-overlay_h:, -overlay_w:] = cv2.applyColorMap(depth, cv2.COLORMAP_JET)
        return tile

    # noinspection PyUnboundLocalVariable
    def run(self):
        signal.signal(signal.SIGTERM, self.sig_handler)
        signal.signal(signal.SIGINT, self.sig_handler)
        video_writer = None
        pool = None
        board_detector = None
        try:
            num_cams = len(self.buffers)
            grid_cols = min(3, num_cams)
            grid_rows = -(-num_cams // grid_cols)

            window_width, window_height = self._create_cv_window()
            tile_w, tile_h = window_width // grid_cols, window_height // grid_rows
            decode_flag = self._jpeg_decode_flag(self.color_resolution, (tile_w, tile_h))
            pool = ThreadPoolExecutor(max_workers=num_cams, thread_name_prefix='monitor')
            slots = np.argsort(np.argsort(self.physical_indices))
            board_detector = LiveBoardDetector(self.calibration_pattern, num_cams) if self.calibration_pattern else None

            grid_image = np.zeros((grid_rows * tile_h, grid_cols * tile_w, 3), dtype=np.uint8)  # (rows * tile_h, cols * tile_w, 3)
            sync_data_fmt = '<QQI' + 'IQQ' * num_cams
            sync_data_size = struct.calcsize(sync_data_fmt)
            video_writer = cv2.VideoWriter(str(self.video_fpath), cv2.VideoWriter_fourcc(*'mp4v'), float(self.fps), (grid_image.shape[1], grid_image.shape[0]))
            if not video_writer.isOpened():
                raise RuntimeError(f"Could not open monitor video writer at {self.video_fpath}")

            last_cluster_pos = 0
            last_counts = [b.write_idx.value for b in self.buffers]
            rates = [0.0] * num_cams
            last_rates_time = last_shown_time = time.monotonic()
            while not self.termination_event.is_set():
                now = time.monotonic()
                if now - last_rates_time >= 1.0:
                    rates = self._camera_rates(last_counts, now - last_rates_time)
                    last_rates_time = now
                self.clusters_available.clear()
                cluster_pos = self.sync_list_head.value
                if cluster_pos <= last_cluster_pos:
                    if now - last_shown_time >= 1.0:
                        cv2.imshow(self.window_name, self._draw_status(grid_image, rates, self.physical_indices, grid_cols, (tile_w, tile_h), synced=False))
                        last_shown_time = now
                        if cv2.waitKey(1) == ord('q'):
                            break
                    self.clusters_available.wait(timeout=0.1)
                    continue
                last_cluster_pos = cluster_pos

                record = self.sync_list[(cluster_pos - 1) % len(self.sync_list)].ljust(sync_data_size, b'\x00')
                sync_data = struct.unpack(sync_data_fmt, record)
                if sync_data[2] != num_cams:
                    continue
                sync_data = sync_data[3:]

                members = [sync_data[i * 3:i * 3 + 3] for i in range(num_cams)]
                tiles = pool.map(lambda m: self._render_tile(m[0], m[2], (tile_w, tile_h), decode_flag), members)
                for (cam_idx, _, _), tile in zip(members, tiles):
                    if tile is not None:
                        x, y = tile_origin(slots[cam_idx], grid_cols, (tile_w, tile_h))
                        grid_image[y:y + tile_h, x:x + tile_w] = tile

                preview = self._draw_status(grid_image, rates, self.physical_indices, grid_cols, (tile_w, tile_h), synced=True)
                if board_detector is not None:
                    board_detector.update([(cam_idx, buffer_idx) for cam_idx, _, buffer_idx in members], self._read_color)
                    board_detector.draw(preview, slots, grid_cols, (tile_w, tile_h))
                cv2.imshow(self.window_name, preview)
                video_writer.write(grid_image)
                last_shown_time = time.monotonic()
                if cv2.waitKey(1) == ord('q'):
                    break
        except Exception as e:
            log(f"Monitor process failed: {e}", 'critical')
        finally:
            if pool is not None:
                pool.shutdown(wait=False)
            if board_detector is not None:
                board_detector.close()
            if video_writer is not None:
                video_writer.release()
            cv2.destroyAllWindows()


# noinspection PyUnresolvedReferences
class CameraProducer(Process):
    """Handles camera acquisition and frame writing to shared memory"""

    def __init__(self,
                 camera_id: int,
                 camera_sn: str,
                 config: dict,
                 ring_buffer: SharedRingBuffer,
                 fs: LocalFilesystem,
                 termination_event: Event,
                 start_barrier: mp.Barrier,
                 color_resolution: tuple = (1920, 1080),
                 color_fps: int = 30,
                 depth_resolution: tuple = (640, 576),
                 depth_fps: int = 30,
                 use_depth: bool = True, ):
        super().__init__(daemon=True)
        self.camera_id = camera_id
        self.camera_sn = camera_sn
        self.config = config
        self.ring_buffer = ring_buffer
        self.termination_event = termination_event
        self.fs = fs
        self.start_barrier = start_barrier
        self.degraded_mode = False
        self.pipeline: Optional[porb.Pipeline] = None
        self.is_stopped = True
        self.profile_path = self.fs.get_root() / 'profiles' / f'{self.camera_sn}.json'
        self._fallback_ts = 0
        self.color_resolution = color_resolution
        self.color_fps = color_fps
        self.depth_resolution = depth_resolution
        self.depth_fps = depth_fps
        self.use_depth = use_depth

    def terminate(self):
        # stop pipeline
        if not self.termination_event.is_set():
            self.termination_event.set()
        if not self.is_stopped:
            self.pipeline.stop()
            self.is_stopped = True
            log(f"[{self.__class__.__name__}::terminate] Camera {self.camera_id:03d} ({self.camera_sn}) stopped "
                f"(captured {self.ring_buffer.write_idx.value}, consumed {self.ring_buffer.read_idx.value} frames).",
                'debug')

    def sig_handler(self, signum, frame):
        # stop pipeline
        if signum in [signal.SIGTERM, signal.SIGINT]:
            self.terminate()
            # Exit the process immediately
            # noinspection PyProtectedMember
            os._exit(0)

    # noinspection PyUnboundLocalVariable
    def run(self):
        signal.signal(signal.SIGTERM, self.sig_handler)
        signal.signal(signal.SIGINT, self.sig_handler)
        try:
            # Initialize camera
            ctx = porb.Context()
            device: porb.Device = ctx.query_devices().get_device_by_serial_number(self.camera_sn)
            # create pipeline
            pipeline = porb.Pipeline(device)
            self.pipeline = pipeline
            # Apply camera configuration
            orb_config, orb_profile_meta = self._configure_camera(device, pipeline)
            self.profile_path.parent.mkdir(exist_ok=True)
            with open(self.profile_path, 'w') as f:
                json.dump(orb_profile_meta, f, indent=2)
            log(f"[{self.__class__.__name__}::run] Camera {self.camera_sn} profile metadata saved at: {self.profile_path}", 'debug')

            def frame_handler(frame):
                if self.termination_event.is_set():
                    return

                try:
                    color_frame = frame.get_color_frame()
                    depth_frame = frame.get_depth_frame()
                    self._process_frames(color_frame, depth_frame)
                except Exception as _e:
                    logging.error(f"Frame processing error: {_e}")
                    if not self.degraded_mode:
                        self.degraded_mode = True
                        logging.warning(f"Entering degraded mode for camera {self.camera_id}")

            # wait for other producers to arrive here
            self.start_barrier.wait()
            pipeline.enable_frame_sync()
            pipeline.start(orb_config, frame_handler)
            self.is_stopped = False
            log(f"[{self.__class__.__name__}::run] Camera {self.camera_sn} started", 'debug')

            self.termination_event.wait()

        except Exception as e:
            logging.critical(f"[{self.__class__.__name__}::run] Camera {self.camera_sn} failed: {e}", exc_info=e)
        finally:
            self.terminate()

    def _configure_camera(self, device, pipeline):
        # Reset state
        # if device.is_property_supported(porb.OBPropertyID.OB_PROP_RESTORE_FACTORY_SETTINGS_BOOL, porb.OBPermissionType.PERMISSION_READ_WRITE):
        #     device.set_bool_property(porb.OBPropertyID.OB_PROP_RESTORE_FACTORY_SETTINGS_BOOL, True)
        # # if device.is_property_supported(porb.OBPropertyID.OB_PROP_TIMESTAMP_OFFSET_INT, porb.OBPermissionType.PERMISSION_READ_WRITE):
        # #     device.set_int_property(porb.OBPropertyID.OB_PROP_TIMESTAMP_OFFSET_INT, 0)
        # if device.is_property_supported(porb.OBPropertyID.OB_PROP_INDICATOR_LIGHT_BOOL, porb.OBPermissionType.PERMISSION_READ_WRITE):
        #     device.set_bool_property(porb.OBPropertyID.OB_PROP_INDICATOR_LIGHT_BOOL, False)
        # if device.is_property_supported(porb.OBPropertyID.OB_PROP_HEARTBEAT_BOOL, porb.OBPermissionType.PERMISSION_READ_WRITE):
        #     device.set_bool_property(porb.OBPropertyID.OB_PROP_HEARTBEAT_BOOL, True)
        # if device.is_property_supported(porb.OBPropertyID.OB_PROP_USB_POWER_STATE_INT, porb.OBPermissionType.PERMISSION_READ_WRITE):
        #     device.set_int_property(porb.OBPropertyID.OB_PROP_USB_POWER_STATE_INT, 0)
        # if device.is_property_supported(porb.OBPropertyID.OB_PROP_DC_POWER_STATE_INT, porb.OBPermissionType.PERMISSION_READ_WRITE):
        #     device.set_int_property(porb.OBPropertyID.OB_PROP_DC_POWER_STATE_INT, 1)
        # # if device.is_property_supported(porb.OBPropertyID.OB_PROP_TIMER_RESET_ENABLE_BOOL, porb.OBPermissionType.PERMISSION_READ_WRITE):
        # #     device.set_bool_property(porb.OBPropertyID.OB_PROP_TIMER_RESET_ENABLE_BOOL, True)
        # if device.is_property_supported(porb.OBPropertyID.OB_PROP_SWITCH_IR_MODE_INT, porb.OBPermissionType.PERMISSION_READ_WRITE):
        #     device.set_int_property(porb.OBPropertyID.OB_PROP_SWITCH_IR_MODE_INT, 0)
        # device.timestamp_reset()
        # Apply synchronization config from JSON
        sync_config = device.get_multi_device_sync_config()
        for key, value in self.config['config'].items():
            if key == 'mode':
                value = getattr(porb.OBMultiDeviceSyncMode, value.upper())
            setattr(sync_config, key, value)

        device.set_multi_device_sync_config(sync_config)
        device.timer_sync_with_host()
        # set depth sensor properties
        if device.is_property_supported(porb.OBPropertyID.OB_PROP_MIN_DEPTH_INT, porb.OBPermissionType.PERMISSION_READ_WRITE) and \
                (device.get_int_property(porb.OBPropertyID.OB_PROP_MIN_DEPTH_INT) != 200 or device.get_int_property(porb.OBPropertyID.OB_PROP_MAX_DEPTH_INT) != 5_000):
            # Set the min Depth value, and the Depth less than the modified value will be set to 0,Unit: mm
            device.set_int_property(porb.OBPropertyID.OB_PROP_MIN_DEPTH_INT, 200)
            # Set the max Depth value, the Depth greater than the modified value will be set to 0, unit mm
            device.set_int_property(porb.OBPropertyID.OB_PROP_MAX_DEPTH_INT, 5_000)
        if device.is_property_supported(porb.OBPropertyID.OB_PROP_DEPTH_PRECISION_LEVEL_INT, porb.OBPermissionType.PERMISSION_READ_WRITE) and \
                device.get_int_property(porb.OBPropertyID.OB_PROP_DEPTH_PRECISION_LEVEL_INT) != porb.OBDepthPrecisionLevel.ONE_MM:
            device.set_int_property(porb.OBPropertyID.OB_PROP_DEPTH_PRECISION_LEVEL_INT, porb.OBDepthPrecisionLevel.ONE_MM)
        # set powerline
        if device.is_property_supported(porb.OBPropertyID.OB_PROP_COLOR_POWER_LINE_FREQUENCY_INT, porb.OBPermissionType.PERMISSION_READ_WRITE) and \
                device.get_int_property(porb.OBPropertyID.OB_PROP_COLOR_POWER_LINE_FREQUENCY_INT) != porb.OBPowerLineFreqMode.FREQUENCY_50HZ:
            device.set_int_property(porb.OBPropertyID.OB_PROP_COLOR_POWER_LINE_FREQUENCY_INT, porb.OBPowerLineFreqMode.FREQUENCY_50HZ)
        # set color sensor properties
        if device.is_property_supported(porb.OBPropertyID.OB_PROP_COLOR_AUTO_EXPOSURE_BOOL, porb.OBPermissionType.PERMISSION_READ_WRITE) and \
                device.get_bool_property(porb.OBPropertyID.OB_PROP_COLOR_AUTO_EXPOSURE_BOOL):
            device.set_bool_property(porb.OBPropertyID.OB_PROP_COLOR_AUTO_EXPOSURE_BOOL, False)
            device.set_int_property(porb.OBPropertyID.OB_PROP_COLOR_EXPOSURE_INT, 120)
            device.set_int_property(porb.OBPropertyID.OB_PROP_COLOR_GAIN_INT, 20)
        if device.is_property_supported(porb.OBPropertyID.OB_PROP_COLOR_AUTO_WHITE_BALANCE_BOOL, porb.OBPermissionType.PERMISSION_READ_WRITE) and \
                device.get_bool_property(porb.OBPropertyID.OB_PROP_COLOR_AUTO_WHITE_BALANCE_BOOL):
            device.set_bool_property(porb.OBPropertyID.OB_PROP_COLOR_AUTO_WHITE_BALANCE_BOOL, False)
            device.set_int_property(porb.OBPropertyID.OB_PROP_COLOR_WHITE_BALANCE_INT, 3700)
        if device.is_property_supported(porb.OBPropertyID.OB_PROP_COLOR_SHARPNESS_INT, porb.OBPermissionType.PERMISSION_READ_WRITE):
            if device.get_int_property(porb.OBPropertyID.OB_PROP_COLOR_SHARPNESS_INT) != 30:
                device.set_int_property(porb.OBPropertyID.OB_PROP_COLOR_SHARPNESS_INT, 30)
            if device.get_int_property(porb.OBPropertyID.OB_PROP_COLOR_SATURATION_INT) != 64:
                device.set_int_property(porb.OBPropertyID.OB_PROP_COLOR_SATURATION_INT, 64)
            if device.get_int_property(porb.OBPropertyID.OB_PROP_COLOR_CONTRAST_INT) != 35:
                device.set_int_property(porb.OBPropertyID.OB_PROP_COLOR_CONTRAST_INT, 35)
        # set up camera profiles
        config = porb.Config()
        c_profile = pipeline.get_stream_profile_list(porb.OBSensorType.COLOR_SENSOR).get_video_stream_profile(*self.color_resolution, porb.OBFormat.MJPG, self.color_fps)
        config.enable_stream(c_profile)
        log(f'[{self.__class__.__name__}::_configure_camera] Using color profile: {c_profile.get_width()}x{c_profile.get_height()}@{c_profile.get_fps()}_{c_profile.get_format()}')
        if self.use_depth:
            d_profile = pipeline.get_stream_profile_list(porb.OBSensorType.DEPTH_SENSOR).get_video_stream_profile(*self.depth_resolution, porb.OBFormat.Y16, self.depth_fps)
            config.enable_stream(d_profile)
            log(f'[{self.__class__.__name__}::_configure_camera] Using depth profile: {d_profile.get_width()}x{d_profile.get_height()}@{d_profile.get_fps()}_{d_profile.get_format()}')
            config.set_depth_scale_require(True)
        config.set_frame_aggregate_output_mode(porb.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
        # get profile metadata
        c_intri = c_profile.get_intrinsic()
        c_dist = c_profile.get_distortion()
        profile_meta = dict(
            color=dict(
                fps=c_profile.get_fps(),
                height=c_profile.get_height(),
                width=c_profile.get_width(),
                intrinsic=dict(
                    fx=c_intri.fx,
                    fy=c_intri.fy,
                    cx=c_intri.cx,
                    cy=c_intri.cy,
                    width=c_intri.width,
                    height=c_intri.height,
                ),
                distortion=dict(
                    k1=c_dist.k1,
                    k2=c_dist.k2,
                    k3=c_dist.k3,
                    k4=c_dist.k4,
                    k5=c_dist.k5,
                    k6=c_dist.k6,
                    p1=c_dist.p1,
                    p2=c_dist.p2,
                ),
            )
        )
        if self.use_depth:
            d_intri = d_profile.get_intrinsic()
            d_dist = d_profile.get_distortion()
            d2c_transform = d_profile.get_extrinsic_to(c_profile)
            profile_meta |= dict(
                depth=dict(
                    fps=d_profile.get_fps(),
                    height=d_profile.get_height(),
                    width=d_profile.get_width(),
                    intrinsic=dict(
                        fx=d_intri.fx,
                        fy=d_intri.fy,
                        cx=d_intri.cx,
                        cy=d_intri.cy,
                        width=d_intri.width,
                        height=d_intri.height,
                    ),
                    distortion=dict(
                        k1=d_dist.k1,
                        k2=d_dist.k2,
                        k3=d_dist.k3,
                        k4=d_dist.k4,
                        k5=d_dist.k5,
                        k6=d_dist.k6,
                        p1=d_dist.p1,
                        p2=d_dist.p2,
                    ),
                    extrinsic_to_color=dict(
                        rot=d2c_transform.rot.tolist(),
                        trans=d2c_transform.transform.tolist(),
                    )
                )
            )
        return config, profile_meta

    def _process_frames(self, color_frame, depth_frame=None):
        try:
            color_data = _as_byte_view(color_frame.get_data())
            color_data_len = color_data.nbytes
            color_ts = int(color_frame.get_timestamp())

            if not self.use_depth or depth_frame is None:
                depth_data = b'\0'
                depth_scale = float(0)
                depth_width, depth_height = 0, 0
                depth_ts = 0
            else:
                depth_data = _as_byte_view(depth_frame.get_data())
                depth_scale = depth_frame.get_depth_scale()
                depth_width, depth_height = depth_frame.get_width(), depth_frame.get_height()
                depth_ts = int(depth_frame.get_timestamp())
            depth_data_len = memoryview(depth_data).nbytes

            frame_meta = struct.pack(FRAME_META_FORMAT, depth_scale, depth_width, depth_height, color_data_len, depth_data_len)
            if color_ts == depth_ts == 0:
                color_ts = depth_ts = self._fallback_ts
                if color_ts == 0:
                    log(f'[{self.__class__.__name__}::_process_frames] Fallback timestamp activated for camera {self.camera_id} ({self.camera_sn})', 'warning')
                self._fallback_ts += 1

            if not self.ring_buffer.write_frame_parts((frame_meta, color_data, depth_data), color_ts, depth_ts):
                log(f"[{self.__class__.__name__}::_process_frames] Camera {self.camera_sn} buffer full - frame dropped", 'warning')

        except Exception as e:
            log(f"[{self.__class__.__name__}::_process_frames] Camera {self.camera_sn} frame processing error: {e}", 'error', exc_info=e)


class StorageConsumer(Process):
    """Handles batch storage to disk using memory-mapped files"""

    def __init__(self,
                 ring_buffer: SharedRingBuffer,
                 fs: IFilesystem,
                 cam_name: str,
                 store_frame_format: str,
                 termination_event: Event,
                 batch_size: int = 100,
                 save_raw_frames: bool = False,
                 nas_buffer: Optional[SharedRingBufferNas] = None,
                 use_depth: bool = True):
        super().__init__(daemon=True)
        self.ring_buffer = ring_buffer
        self.fs = fs
        self.cam_name = cam_name
        self.store_frame_format = store_frame_format
        self.termination_event = termination_event
        self.batch_size = batch_size
        self.save_raw_frames = save_raw_frames
        self.batch = []
        self.last_flush = time.monotonic()
        self.nas_buffer = nas_buffer
        self.use_depth = use_depth

    def terminate(self):
        if not self.termination_event.is_set():
            self.termination_event.set()
        time.sleep(0.1)
        # print(f"[{self.__class__.__name__}::sig_handler] Terminating {self.cam_name}. Remaining frames: "
        #       f"{self.ring_buffer.write_idx.value, self.ring_buffer.read_idx.value}")
        # Flush remaining frames
        while self.ring_buffer.write_idx.value > self.ring_buffer.read_idx.value:
            log(f"[{self.__class__.__name__}::terminate] Flushing remaining frames for {self.cam_name}: "
                f"{self.ring_buffer.write_idx.value - self.ring_buffer.read_idx.value}", 'debug')
            data, color_timestamp, depth_timestamp = self.ring_buffer.read_frame()
            if data:
                self.batch.append((data, color_timestamp, depth_timestamp))
            # Flush based on size or time
            if len(self.batch) >= self.batch_size or (time.monotonic() - self.last_flush) > 1.0:
                self._flush_batch()
        self._flush_batch()

    def sig_handler(self, signum, frame):
        if signum in [signal.SIGTERM, signal.SIGINT]:
            self.terminate()
            # Exit the process immediately
            # noinspection PyProtectedMember
            os._exit(0)

    def run(self):
        signal.signal(signal.SIGTERM, self.sig_handler)
        signal.signal(signal.SIGINT, self.sig_handler)
        try:
            if self.save_raw_frames:
                (self.fs.get_root() / 'raw_color' / self.cam_name).mkdir(parents=True, exist_ok=True)
                if self.use_depth:
                    (self.fs.get_root() / 'raw_depth' / self.cam_name).mkdir(parents=True, exist_ok=True)
            else:
                (self.fs.get_root() / self.cam_name).mkdir(parents=True, exist_ok=True)

            while True:
                self.ring_buffer.data_available.clear()
                received_frame = False
                while True:
                    data, color_timestamp, depth_timestamp = self.ring_buffer.read_frame()
                    if data is None:
                        break
                    received_frame = True
                    self.batch.append((data, color_timestamp, depth_timestamp))

                    if len(self.batch) >= self.batch_size:
                        self._flush_batch()

                if self.termination_event.is_set() and self.ring_buffer.read_idx.value >= self.ring_buffer.write_idx.value:
                    self._flush_batch()
                    break

                if self.batch and time.monotonic() - self.last_flush >= 1.0:
                    self._flush_batch()

                if not received_frame:
                    self.ring_buffer.data_available.wait(timeout=0.1)

        except Exception as e:
            log(f"Storage consumer failed: {e}", 'critical', exc_info=e)
            raise

    def _flush_batch(self):
        if not self.batch:
            return

        try:
            if self.save_raw_frames:
                self._save_raw_frames()
            else:
                self._save_hdf5_batch()

            self.batch.clear()
            self.last_flush = time.monotonic()
        except Exception as e:
            log(f'[{self.__class__.__name__}::_flush_batch] Batch storage failed: {e}', 'error', exc_info=e)
            raise

    def _save_hdf5_batch(self):
        first_color_ts, last_color_ts = self.batch[0][1], self.batch[-1][1]
        first_depth_ts, last_depth_ts = self.batch[0][2], self.batch[-1][2]
        first_ts, last_ts = min(first_color_ts, first_depth_ts), max(last_color_ts, last_depth_ts)
        filename = f'{first_ts:08d}-{last_ts:08d}.h5'
        path = self.fs.get_root() / self.cam_name / filename
        depth_group_created = False
        depth_group = None
        with PathUtils.atomic_path(path) as tmp_path, h5py.File(tmp_path, 'w') as hf:
            color_group = hf.create_group('color')
            for data, color_timestamp, depth_timestamp in self.batch:
                # Unpack data
                depth_scale, depth_width, depth_height, color_data_len, depth_data_len = struct.unpack(FRAME_META_FORMAT, data[:FRAME_META_SIZE])
                # Store color data
                color_data_bytes = data[FRAME_META_SIZE:FRAME_META_SIZE + color_data_len]
                color_data = np.frombuffer(color_data_bytes, dtype=np.uint8)
                color_group.create_dataset(str(color_timestamp), data=color_data)
                # Store depth data
                if self.use_depth and depth_height > 1 and depth_width > 1:
                    if not depth_group_created:
                        depth_group = hf.create_group('depth')
                        depth_group_created = True
                    depth_data_bytes = data[FRAME_META_SIZE + color_data_len:FRAME_META_SIZE + color_data_len + depth_data_len]
                    depth_data = np.frombuffer(depth_data_bytes, dtype=np.uint16).reshape((depth_height, depth_width))
                    depth_dataset = depth_group.create_dataset(str(depth_timestamp), data=depth_data)
                    depth_dataset.attrs['scale'] = depth_scale
                    depth_dataset.attrs['width'] = depth_width
                    depth_dataset.attrs['height'] = depth_height

        # inform NAS uploader
        if self.nas_buffer is not None:
            self.nas_buffer.write_frame(str(path))

    def _save_raw_frames(self):
        for data, color_timestamp, depth_timestamp in self.batch:
            # Unpack data
            depth_scale, depth_width, depth_height, color_data_len, depth_data_len = struct.unpack(FRAME_META_FORMAT, data[:FRAME_META_SIZE])

            # Extract color data
            color_data_bytes = data[FRAME_META_SIZE:FRAME_META_SIZE + color_data_len]
            color_path = self.fs.get_root() / 'raw_color' / self.cam_name / self.store_frame_format.format(frame=int(color_timestamp))
            with open(color_path, 'wb') as f:
                f.write(color_data_bytes)

            # Extract depth data
            if self.use_depth and depth_width > 1 and depth_height > 1:
                depth_data_bytes = data[FRAME_META_SIZE + color_data_len:FRAME_META_SIZE + color_data_len + depth_data_len]
                depth_data = np.frombuffer(depth_data_bytes, dtype=np.uint16).reshape((depth_height, depth_width))
                # Save depth frame
                depth_path = (self.fs.get_root() / 'raw_depth' / self.cam_name / self.store_frame_format.format(frame=int(depth_timestamp))).with_suffix('.npy')
                np.save(str(depth_path), depth_data)

            # inform NAS uploader
            if self.nas_buffer is not None:
                if self.use_depth and depth_width > 1 and depth_height > 1:
                    self.nas_buffer.write_frame(str(color_path), str(depth_path))
                else:
                    self.nas_buffer.write_frame(str(color_path))


class LiveStager(Process):
    """
    Stage closed h5 batches into the CaptureStudio cache while the cameras are still recording, so that processing can
    start right after a capture stops. Capture always has priority: the stager runs at the lowest CPU priority and
    pauses while any camera's ring buffer is filling up. Staging is resumable, so being cut short is harmless and the
    post-capture download simply finishes whatever is left.

    Parameters
    ----------
    capture_root : Path
        The capture folder, e.g. out/Captures/l12_d12_c12_synced_@10_12_2026_19_12_22.
    cam_names : List[str]
        Camera folders staged by this worker, e.g. ["001 (CL8K14100B4)", "004 (CL8K14100LT)"].
    cache_root : Path
        The session's CaptureStudio cache folder, e.g. $CAPTURESTUDIO_CACHE/Captures_Local/<capture folder name>.
    buffers : List[SharedRingBuffer]
        The camera ring buffers, watched for back-pressure.
    termination_event : Event
        Set once storage has written its last batch. The worker then stages what is left and finalizes its cameras.
    max_buffer_fill : float, optional
        Fraction of a ring buffer in use above which staging pauses.
    poll_interval : float, optional
        Seconds between scans for new batches.
    """

    def __init__(self, capture_root: Path, cam_names: List[str], cache_root: Path, buffers: List[SharedRingBuffer], termination_event: Event, max_buffer_fill: float = 0.25, poll_interval: float = 0.5):
        super().__init__(daemon=True)
        self.capture_root = Path(capture_root)
        self.cam_names = cam_names
        self.cache_root = Path(cache_root)
        self.buffers = buffers
        self.termination_event = termination_event
        self.max_buffer_fill = max_buffer_fill
        self.poll_interval = poll_interval

    def _capture_is_busy(self) -> bool:
        return any(b.write_idx.value - b.read_idx.value > self.max_buffer_fill * b.num_slots for b in self.buffers)

    def run(self):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        os.nice(19)
        from tasks.download import cam_cache_path, download_from_nas, stage_h5_batch
        staged = {cam_name: set() for cam_name in self.cam_names}
        last_good_jpeg = dict.fromkeys(self.cam_names)
        try:
            while True:
                finishing = self.termination_event.is_set()
                num_staged = 0
                for cam_name in self.cam_names:
                    for h5_path in sorted((self.capture_root / cam_name).glob('*.h5'), key=lambda x: int(x.stem.split('-')[0])):
                        if h5_path.name in staged[cam_name]:
                            continue
                        while not self.termination_event.is_set() and self._capture_is_busy():
                            self.termination_event.wait(self.poll_interval)
                        last_good_jpeg[cam_name] = stage_h5_batch(h5_path, cam_cache_path(self.cache_root, cam_name), last_good_jpeg=last_good_jpeg[cam_name])
                        staged[cam_name].add(h5_path.name)
                        num_staged += 1
                if finishing:
                    break
                if num_staged == 0:
                    self.termination_event.wait(self.poll_interval)
            for cam_name in self.cam_names:
                download_from_nas(str(self.capture_root.parent), self.capture_root.name, cam_name, str(self.cache_root), str(self.capture_root.parent))
        except Exception as e:
            log(f'[{self.__class__.__name__}::run] Live staging of {self.cam_names} stopped: {e}. The post-capture download will finish it.', 'warning', exc_info=None if isinstance(e, ValueError) else e)


class CaptureSystem:
    """Main capture system management class"""

    def __init__(self,
                 num_cameras: int = 12,
                 num_depth_cameras: int = 12,
                 primary_camera: Optional[int] = None,
                 freerun_mode: bool = False,
                 date_fmt: str = "%d_%m_%Y_%H_%M_%S",
                 cam_names: Union[List[str], str] = '__auto__',
                 store_frame_format: str = '{frame:06d}.jpg',
                 use_4k_color: bool = False,
                 use_1k_depth: bool = False,
                 sync_color_fps_to_depth: bool = False,
                 num_mem_slots: int = 64,
                 slot_size_mb: int = 8,
                 storage_batch_size: int = 100,
                 store_using_h5: bool = False,
                 nas_root: Optional[str] = None,
                 experiment_name: Optional[str] = None,
                 color_fps: Optional[int] = None,
                 depth_fps: Optional[int] = None,
                 create_shm: bool = True,
                 **metadata):
        self._constructor_args = {k: v for k, v in locals().items() if k != 'self'}
        self.metadata = metadata
        self.config_fpath = PathUtils.config_path() / 'orbbec' / f'c{num_cameras}.json'
        self.config_name = self.config_fpath.stem
        self.primary_camera = primary_camera
        self.freerun_mode = freerun_mode
        if freerun_mode:
            self.config_name += '_freerun'
        else:
            self.config_name += '_synced'
        self.experiment_name = experiment_name if experiment_name is not None else \
            f"l{num_cameras}_d{num_depth_cameras}_{self.config_name.lower().strip()}_@{datetime.now(pytz.timezone('Europe/Zurich')).strftime(date_fmt)}"
        self.cam_names = cam_names
        self.num_cameras = num_cameras
        self.store_frame_format = store_frame_format
        self.store_using_h5 = store_using_h5
        self.storage_batch_size = storage_batch_size
        self.use_4k_color = use_4k_color
        self.use_1k_depth = use_1k_depth
        self.sync_color_fps_to_depth = sync_color_fps_to_depth
        self.depth_resolution = (1024, 1024) if use_1k_depth else (640, 576)
        self.depth_fps = depth_fps if depth_fps is not None else (30 if not use_1k_depth else 15)
        self.color_resolution = (3840, 2160) if use_4k_color else (1920, 1080)
        self.color_fps = color_fps if color_fps is not None else (30 if not sync_color_fps_to_depth else self.depth_fps)

        self.config = self.load_config()
        self.context = self.load_context() if porb else None
        self.termination_event = Event()
        self.sync_termination_event = Event()
        self.nas_termination_event = Event()

        # Initialize status variables
        self.is_recording = mp.Value('b', False)
        self.start_time = mp.Value('d', 0.0)
        self.frame_counts = [mp.Value('i', 0) for _ in range(num_cameras)]
        self.sync_data_available = Event()
        self.clusters_available = Event()
        self.nas_data_available = Event() if nas_root is not None and create_shm else None

        # Initialize shared memory buffers
        self.num_mem_slots = num_mem_slots
        self.slot_size_mb = slot_size_mb

        self.idx2ts_lists = [
            _shareable_list([0] * 100_000, name=f"cam_{i}_idx2ts_list") if create_shm else
            [0] * 100_000
            for i in range(num_cameras)
        ]

        self.video_buffers = [
            SharedRingBuffer(
                name=f"cam_{i}_buffer",
                num_slots=num_mem_slots,
                idx2ts_list=self.idx2ts_lists[i],
                slot_size=slot_size_mb * 1024 * 1024,
                frame_count=self.frame_counts[i],
                timestamps_available=self.sync_data_available,
            ) if create_shm else
            None
            for i in range(num_cameras)
        ]
        self.consumers = []
        self.producers = []
        self.sync_process: Optional[SyncProcess] = None
        self.monitor_process = None
        self.nas_uploader = None

        # Filesystem setup
        self.fs = LocalFilesystem(root=PathUtils.out_path() / 'Captures' / self.experiment_name)
        self.use_nas = nas_root is not None
        self.nas_root = nas_root
        self.nas_buffers = None
        if self.use_nas:
            self.nas_buffers = [
                SharedRingBufferNas(
                    name=f"nas_buffer_{i}",
                    delimiter=';',
                    data_available=self.nas_data_available,
                ) if create_shm else
                None
                for i in range(num_cameras)
            ]
        self.num_depth_cameras = num_depth_cameras

    def state(self):
        # return all constructor args
        return self._constructor_args

    @classmethod
    def from_state(cls, state):
        if 'config_name' in state:
            num_cameras = 12
            config_name = state.pop('config_name')
            depth_delay = config_name.split('_')[-1]
            if depth_delay == '225':
                num_depth_cameras = 6
            elif depth_delay == '165':
                num_depth_cameras = 8
            else:
                num_depth_cameras = 12
            state['freerun_mode'] = 'sync' not in config_name
            state['num_cameras'] = num_cameras
            state['num_depth_cameras'] = num_depth_cameras
        if 'color_fps' not in state:
            state['color_fps'] = 30
        if 'depth_fps' not in state:
            state['depth_fps'] = 15 if not state.get('use_1k_depth', False) else (30 if state.get('sync_color_fps_to_depth', False) else 15)
        if 'freerun_mode' not in state:
            state['freerun_mode'] = False
        state['create_shm'] = False  # do not create shared memory when loading from state
        return cls(**state)

    def start_nas_uploader(self):
        if self.nas_uploader is None:
            self.nas_uploader = NASUploader(
                self.nas_buffers,
                nas_root=self.nas_root,
                local_root=str(self.fs.get_root()),
                experiment_name=self.experiment_name,
                cam_names=[c.cam_name for c in self.consumers],
                store_using_h5=self.store_using_h5,
                termination_event=self.nas_termination_event,
            )
        self.nas_uploader.start()

    def start_monitor(self, calibration_pattern: Optional[str] = None):
        """
        Open the live preview.

        Parameters
        ----------
        calibration_pattern : str, optional
            For calibration captures, the board's pattern folder, so the preview shows where the board is detected.
        """
        self.monitor_process = MonitorProcess(
            buffers=self.video_buffers[:len(self.producers)],
            sync_list=self.sync_process.cluster_sl,
            sync_list_head=self.sync_process.cluster_write_pos,
            video_fpath=self.fs.get_root() / 'monitor.mp4',
            termination_event=self.termination_event,
            clusters_available=self.clusters_available,
            fps=self.color_fps,
            color_resolution=self.color_resolution,
            physical_indices=[int(p.camera_id) for p in self.producers],
            calibration_pattern=calibration_pattern,
        )
        self.monitor_process.start()

    def start(self):
        """Start all capture and storage processes"""
        if not self.is_recording.value:
            self.is_recording.value = True
            self.start_time.value = time.time()
            try:
                ctx = self.context
                device_list = ctx.query_devices()
                curr_device_cnt = device_list.get_count()
                if curr_device_cnt == 0:
                    log(f'[{self.__class__.__name__}::__setup__] No device connected', 'critical')
                    raise RuntimeError('No camera devices are connected')
                if curr_device_cnt < self.num_cameras:
                    log(f'[{self.__class__.__name__}::start] Only {curr_device_cnt} of {self.num_cameras} configured cameras are connected', 'warning')
                if curr_device_cnt > self.num_cameras:
                    log(f'[{self.__class__.__name__}::__setup__] Too many devices connected: {curr_device_cnt}',
                        'critical')
                    raise RuntimeError(
                        f'Too many devices connected: {curr_device_cnt} (configured for {self.num_cameras})'
                    )

                log(f'[{self.__class__.__name__}::start] Setting up {device_list.get_count()} devices...', 'info')
                total_cameras = device_list.get_count()
                start_barrier = mp.Barrier(total_cameras, timeout=10)
                pbar = tqdm(range(total_cameras), desc='Connecting devices')
                self.producers.clear()
                self.consumers.clear()
                vs = sorted([v for v in self.config.values()], key=lambda x: int(x['physical_index']))
                all_serial_numbers_by_phy_index = [v['serial_number'] for v in vs]
                num_diff = self.num_cameras - self.num_depth_cameras
                if num_diff > 0:
                    depth_serial_numbers = all_serial_numbers_by_phy_index[num_diff // 2:-num_diff // 2]
                else:
                    depth_serial_numbers = all_serial_numbers_by_phy_index
                log(f'[{self.__class__.__name__}::start] Depth cameras: {depth_serial_numbers}', 'info')
                # Start camera producers and storage consumers
                for i in pbar:
                    device = device_list.get_device_by_index(i)
                    serial_number = device.get_device_info().get_serial_number()
                    pbar.set_postfix_str(f'{serial_number}')
                    self.video_buffers[i].name = f'cam{self.config[serial_number]["physical_index"]}_video_buffer'
                    self.producers.append(
                        CameraProducer(
                            camera_id=self.config[serial_number]['physical_index'],
                            camera_sn=serial_number,
                            config=self.config[serial_number],
                            ring_buffer=self.video_buffers[i],
                            termination_event=self.termination_event,
                            fs=self.fs,
                            start_barrier=start_barrier,
                            color_resolution=self.color_resolution,
                            color_fps=self.color_fps,
                            depth_resolution=self.depth_resolution,
                            depth_fps=self.depth_fps,
                            use_depth=serial_number in depth_serial_numbers,
                        )
                    )
                    self.consumers.append(
                        StorageConsumer(
                            ring_buffer=self.video_buffers[i],
                            fs=self.fs,
                            cam_name=f'{(self.config[serial_number]["physical_index"]):03d} ({serial_number})',
                            termination_event=self.termination_event,
                            batch_size=self.storage_batch_size,
                            store_frame_format=self.store_frame_format,
                            save_raw_frames=not self.store_using_h5,
                            nas_buffer=self.nas_buffers[i] if self.use_nas else None,
                            use_depth=serial_number in depth_serial_numbers,
                        )
                    )
                for p in self.producers + self.consumers:
                    p.start()
                self.sync_process = SyncProcess(
                    buffers=self.video_buffers[:total_cameras],
                    file_path=self.fs.get_root() / 'multi_sync.info',
                    termination_event=self.sync_termination_event,
                    timestamps_available=self.sync_data_available,
                    clusters_available=self.clusters_available,
                    fps=self.color_fps,
                )
                self.sync_process.start()
                log(f'[{self.__class__.__name__}::start] Capture system started', 'info')
            except Exception as e:
                logging.critical(f"System startup failed: {e}", exc_info=e)
                self.stop()
                raise

    def failed_processes(self) -> List[str]:
        """
        Name the essential capture processes that have died while recording.

        A dead camera producer, storage consumer or sync process means frames are no longer captured, stored or matched,
        so the capture should stop. The monitor is not essential and is left out.

        Returns
        -------
        list of str
            One label per dead process, empty while everything runs.
        """
        named = [(f'producer {p.camera_sn}', p) for p in self.producers] + [(f'storage {c.cam_name}', c) for c in self.consumers]
        if self.sync_process is not None:
            named.append(('sync', self.sync_process))
        return [f'{name} (exit code {proc.exitcode})' for name, proc in named if proc.exitcode is not None]

    def _stop_process(self, proc: Process, timeout: float, name: str):
        """
        Wait for a process to finish, and stop it forcibly if it does not.

        A process left running would keep the cameras open, so after ``timeout`` it is asked to terminate and then
        killed.

        Parameters
        ----------
        proc : Process
            The process to stop.
        timeout : float
            Seconds to wait for it to finish on its own.
        name : str
            Label used in the log.
        """
        if not proc.is_alive():
            return
        proc.join(timeout=timeout)
        if proc.is_alive():
            log(f'[{self.__class__.__name__}::stop] {name} did not stop within {timeout:.0f} s, terminating it', 'error')
            proc.terminate()
            proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)

    def stop(self):
        """Stop all processes and clean up resources"""
        if self.is_recording.value:
            self.is_recording.value = False
            self.termination_event.set()

            if self.monitor_process is not None:
                self._stop_process(self.monitor_process, 5, 'Monitor process')

            # Stop the producers
            time.sleep(0.1)
            for p in self.producers:
                self._stop_process(p, 5, f'Camera producer {p.camera_sn}')
            log(f"[{self.__class__.__name__}::stop] Camera producers stopped", 'debug')
            self.sync_termination_event.set()

            for c in self.consumers:
                self._stop_process(c, 60, f'Consumer {c.cam_name}')
                if c.exitcode not in (None, 0):
                    log(f"[{self.__class__.__name__}::stop] Consumer failed: {c.cam_name} (exit code {c.exitcode})", 'error')
            log(f"[{self.__class__.__name__}::stop] Camera consumers stopped", 'debug')

            if self.use_nas and self.nas_uploader is not None:
                self.nas_termination_event.set()

            # Stop the sync process
            if self.sync_process is not None:
                self._stop_process(self.sync_process, 10, 'Sync process')
                log(f"[{self.__class__.__name__}::stop] Sync process stopped", 'debug')

            # Close shared memory buffers
            time.sleep(0.1)
            for buf in self.video_buffers:
                buf.close()
            log(f"[{self.__class__.__name__}::stop] Shared memory buffers closed", 'debug')

            # Stop the NAS uploader
            if self.use_nas and self.nas_uploader is not None:
                self._stop_process(self.nas_uploader, 60 * 10, 'NAS uploader')
                if self.nas_uploader.exitcode not in (None, 0):
                    log(f"[{self.__class__.__name__}::stop] NAS uploader failed (exit code {self.nas_uploader.exitcode})", 'error')
                else:
                    log(f"[{self.__class__.__name__}::stop] NAS uploader stopped", 'info')

                # Close NAS buffers
                for buf in self.nas_buffers:
                    if buf is not None:
                        buf.close()
                log(f"[{self.__class__.__name__}::stop] NAS buffers closed", 'debug')

            time.sleep(0.1)
            log(f"[{self.__class__.__name__}::stop] Capture system stopped", 'info')

    def load_config(self) -> OrderedDict:
        """Load camera configuration from JSON file"""
        log(f'[{self.__class__.__name__}::load_config] Loading config from {self.config_fpath}')
        with open(self.config_fpath) as f:
            config = json.load(f)
        primary_camera = self.primary_camera if self.primary_camera is not None else int(config.get('primary', 2))
        secondary_mode = config.get('secondary_mode', 'SECONDARY')
        config_out = []
        m = 1
        for device in config['devices']:
            sync_mode = 'FREE_RUN' if self.freerun_mode else ('PRIMARY' if int(device['physical_index']) == primary_camera else secondary_mode)
            # set depth delay
            if sync_mode == secondary_mode:
                depth_delay = (m % 8) * 160
                m += 1
            else:
                depth_delay = 0
            # setup sync config
            device['config'] = dict(
                mode=sync_mode,
                color_delay_us=0,
                depth_delay_us=depth_delay,
                # trigger_to_image_delay_us=0,
                # trigger_out_enable=True,
                # trigger_out_delay_us=0,
                # frames_per_trigger=1,
            )
            config_out.append((device['serial_number'], device))
        config_out = OrderedDict(config_out)
        return config_out

    @staticmethod
    def reboot_cameras(timeout: float = 60.0) -> int:
        """
        Reboot every connected camera and wait until they are all back. A camera whose capture process was killed can
        keep refusing configuration changes until it is rebooted.

        Parameters
        ----------
        timeout : float, optional
            Seconds to wait for the cameras to reappear.

        Returns
        -------
        int
            Number of cameras that were rebooted.
        """
        assert porb is not None, 'pyorbbecsdk is required to reboot the cameras.'
        ctx = porb.Context()
        device_list = ctx.query_devices()
        num_devices = device_list.get_count()
        for i in range(num_devices):
            device_list.get_device_by_index(i).reboot()
        log(f'[CaptureSystem::reboot_cameras] Rebooting {num_devices} cameras...', 'info')
        time.sleep(5)
        deadline = time.monotonic() + timeout
        while ctx.query_devices().get_count() < num_devices:
            if time.monotonic() > deadline:
                raise TimeoutError(f'Only {ctx.query_devices().get_count()} of {num_devices} cameras came back after rebooting')
            time.sleep(1)
        return num_devices

    @classmethod
    def generate_config(cls, primary_camera: Optional[int] = None, write: bool = True) -> Tuple[Path, dict]:
        """
        Build the camera config (``config/orbbec/c<N>.json``) for the cameras connected right now.

        Cameras already listed in an existing config keep their physical index; new ones are appended in serial-number
        order. Physical indices must follow the cameras' order around the stage, so check them after a first run.

        Parameters
        ----------
        primary_camera : int, optional
            Physical index of the camera that drives the sync cable. Defaults to the existing config's, or 1.
        write : bool, optional
            Write the config to disk. If False, the config is only returned.

        Returns
        -------
        Tuple[Path, dict]
            Path of the config and its content.
        """
        assert porb is not None, 'pyorbbecsdk is required to list the connected cameras.'
        ctx = porb.Context()
        device_list = ctx.query_devices()
        serial_numbers = sorted(device_list.get_device_by_index(i).get_device_info().get_serial_number() for i in range(device_list.get_count()))
        assert serial_numbers, 'No Orbbec camera is connected.'

        config_fpath = PathUtils.config_path() / 'orbbec' / f'c{len(serial_numbers)}.json'
        known = {}
        if config_fpath.exists():
            with open(config_fpath) as f:
                previous = json.load(f)
            known = {d['serial_number']: int(d['physical_index']) for d in previous['devices'] if d['serial_number'] in serial_numbers}
            primary_camera = primary_camera if primary_camera is not None else int(previous.get('primary', 1))
        free_indices = iter(i for i in range(1, len(serial_numbers) + 1) if i not in known.values())
        devices = [dict(serial_number=sn, physical_index=known.get(sn) or next(free_indices)) for sn in serial_numbers]
        config = dict(primary=primary_camera if primary_camera is not None else 1, devices=sorted(devices, key=lambda d: d['physical_index']))

        if write:
            config_fpath.parent.mkdir(parents=True, exist_ok=True)
            with open(config_fpath, 'w') as f:
                json.dump(config, f, indent=2)
        return config_fpath, config

    def load_context(self):
        # noinspection PyArgumentList
        porb.Context.set_logger_level(porb.OBLogLevel.ERROR)
        sdk_config_fpath = PathUtils.config_path() / 'orbbec' / 'orbbec_sdk.xml'
        ctx = porb.Context(str(sdk_config_fpath)) if sdk_config_fpath.exists() else porb.Context()
        ctx.enable_multi_device_sync(60_000)
        return ctx

    def generate_caliscope(self):
        """Generate calibration files using FFmpaeg"""
        caliscope_root = self.fs.get_root() / 'caliscope'
        caliscope_root.mkdir(exist_ok=True)

        intrinsic_root = caliscope_root / 'calibration' / 'intrinsic'
        intrinsic_root.mkdir(parents=True, exist_ok=True)

        for i in range(self.num_cameras):
            cam_name = f"cam_{i}"
            frames_root = self.fs.get_root() / 'raw_color' / cam_name
            if not frames_root.exists():
                continue

            with open(frames_root / 'ffmpeg_input.txt', 'wb') as outfile:
                for filename in sorted(frames_root.glob('*.jpg')):
                    outfile.write(f"file '{str(filename)}'\n".encode())
                    outfile.write(f"duration {1 / 30:.6f}\n".encode())

            output_file = intrinsic_root / f'port{i + 1}.mp4'
            cmd = f"ffmpeg -r 30 -f concat -safe 0 -i \"{str(frames_root / 'ffmpeg_input.txt')}\" " \
                  f"-c:v libx265 -pix_fmt yuv420p \"{str(output_file)}\""

            try:
                subprocess.run(cmd, shell=True, check=True)
                logging.info(f"Created calibration video for {cam_name} at {output_file}")
            except subprocess.CalledProcessError as e:
                logging.error(f"Failed to create calibration video for {cam_name}: {e}")


if __name__ == "__main__":
    import click

    @click.command()
    @click.option("--primary-camera", type=click.IntRange(min=1), default=None, help="Physical index of the camera that drives the sync cable (default: keep the config's, or 1).")
    @click.option("--dry-run", is_flag=True, help="Print the config instead of writing it.")
    @click.option("--reboot", is_flag=True, help="Reboot every connected camera first, e.g. after a crashed capture left one unresponsive.")
    def write_camera_config(primary_camera: Optional[int], dry_run: bool, reboot: bool):
        """List the connected Orbbec cameras and write config/orbbec/c<N>.json for them."""
        if reboot:
            CaptureSystem.reboot_cameras()
        config_fpath, config = CaptureSystem.generate_config(primary_camera=primary_camera, write=not dry_run)
        for device in config['devices']:
            click.echo(f"  {device['physical_index']:>3d}  {device['serial_number']}{'  (primary)' if device['physical_index'] == config['primary'] else ''}")
        click.echo(f"{'Would write' if dry_run else 'Wrote'} {config_fpath}")

    write_camera_config()
