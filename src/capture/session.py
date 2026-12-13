import copy
import json
import signal
import os
import shutil
import struct
import sys
import threading
import time
from bisect import bisect_right
from datetime import datetime
from multiprocessing import Event
from pathlib import Path
from typing import Union, Literal, Optional, List, Dict, Tuple

import click
import h5py
from dotenv import load_dotenv

src_root = Path(__file__).resolve().parent.parent
sys.path.append(str(src_root))
sys.path.append(str(src_root.parent / 'resources' / 'submodules' / 'videoflow'))
load_dotenv(str(src_root.parent / '.env'))

from capture.setup import CaptureSystem, LiveStager
from utils.filesystem import LocalFilesystem

from celery.canvas import chain
from celery.result import AsyncResult

from tasks.calibration import DEFAULT_CALIBRATION_PATTERN
from tasks.download import cam_cache_path, staged_marker
from tasks.pipeline import TaskSpec, GroupSpec, ChainSpec, ChordSpec, Stage, Pipeline
from utils.excel import ExcelUtils
from utils.misc import log, PathUtils, env_get

load_dotenv(PathUtils.project_path() / '.env')


class CaptureSession:
    def __init__(self,
                 system: CaptureSystem,
                 live_monitor: bool = False,
                 is_calibration: bool = False,
                 calibration_pattern: Optional[str] = None,
                 board_square_size_cm: Optional[float] = None,
                 live_staging: bool = False,
                 **session_metadata):
        self.system = system
        self.use_nas = system.use_nas
        self.live_monitor = live_monitor
        self.live_staging = live_staging and system.store_using_h5
        self.stagers: List[LiveStager] = []
        self.staging_termination_event = Event()
        self.is_calibration = is_calibration
        self.calibration_pattern = calibration_pattern
        self.board_square_size_cm = board_square_size_cm
        self.monitor_thread: Optional[threading.Thread] = None
        if session_metadata is not None:
            self.session_metadata = session_metadata
        if 'start_time' not in session_metadata:
            self.session_metadata['start_time'] = None
        if 'end_time' not in session_metadata:
            self.session_metadata['end_time'] = None
        if 'duration' not in session_metadata:
            self.session_metadata['duration'] = None
        if 'frame_counts' not in session_metadata:
            self.session_metadata['frame_counts'] = []

    def state(self):
        # Capture all constructor args
        return dict(
            system=self.system.state(),
            live_monitor=self.live_monitor,
            is_calibration=self.is_calibration,
            calibration_pattern=self.calibration_pattern,
            board_square_size_cm=self.board_square_size_cm,
            session_metadata=self.session_metadata
        )

    @classmethod
    def from_state(cls, state):
        state = copy.copy(state)
        state['system'] = CaptureSystem.from_state(state['system'])
        session = cls(**state)
        if session.use_nas:
            from capture.setup import NASUploader
            session.system.nas_uploader = NASUploader(
                session.system.nas_buffers,
                nas_root=session.system.nas_root,
                local_root=str(session.system.fs.get_root()),
                experiment_name=session.system.experiment_name,
                cam_names=[_.name for _ in sorted([d for d in session.system.fs.get_root().iterdir() if d.is_dir() and d.name != 'caliscope'], key=lambda p: PathUtils.cam_index(p.name))],
                store_using_h5=session.system.store_using_h5,
                termination_event=session.system.nas_termination_event,
            )
        return session

    def start(self):
        """Start the capture system with optional monitoring"""
        if not self.system.is_recording.value:
            self.session_metadata['start_time'] = datetime.now()
            self.system.start()
            if self.live_monitor:
                self.system.start_monitor(calibration_pattern=self.calibration_pattern if self.is_calibration else None)
            if self.use_nas:
                self.system.start_nas_uploader()
            if self.live_staging:
                self.start_live_staging()

    def start_live_staging(self):
        """
        Stage the capture into the CaptureStudio cache while recording, split over a few low-priority workers. The cache
        folder is the one ``SyncedSession.from_capture`` uses, so ``capture.submit`` finds the cameras already staged.
        """
        cam_names = [c.cam_name for c in self.system.consumers]
        num_workers = max(1, min(len(cam_names), (os.cpu_count() or 8) // 8))
        cache_root = SyncedSession.local_cache_path(self.system.fs.get_root())
        self.stagers = [
            LiveStager(
                capture_root=self.system.fs.get_root(),
                cam_names=cam_names[i::num_workers],
                cache_root=cache_root,
                buffers=self.system.video_buffers[:len(cam_names)],
                termination_event=self.staging_termination_event,
            )
            for i in range(num_workers)
        ]
        for stager in self.stagers:
            stager.start()
        log(f'[{self.__class__.__name__}::start_live_staging] Live staging into {cache_root} with {num_workers} workers', 'info')

    def finish_live_staging(self, timeout: float = 600.0):
        """Let the live stagers stage the last batches and finalize their cameras, after storage has stopped."""
        if not self.stagers:
            return
        log(f'[{self.__class__.__name__}::finish_live_staging] Finishing live staging...', 'info')
        self.staging_termination_event.set()
        deadline = time.monotonic() + timeout
        for stager in self.stagers:
            stager.join(timeout=max(0.0, deadline - time.monotonic()))
            if stager.is_alive():
                log(f'[{self.__class__.__name__}::finish_live_staging] Live staging of {stager.cam_names} did not finish in time; capture.submit will finish it.', 'warning')
                stager.terminate()
        self.stagers.clear()

    # noinspection PyUnresolvedReferences
    def stop(self):
        """Stop the capture system and clean up resources"""
        if self.system.is_recording.value:
            # noinspection PyTypedDict
            self.session_metadata['end_time'] = datetime.now()
            self.session_metadata['duration'] = (self.session_metadata['end_time'] - self.session_metadata['start_time']
                                                 ).total_seconds()
            # Get all profile files' contents and remove files
            self.session_metadata['cam_profiles'] = {}
            try:
                for p in self.system.producers:
                    if not p.profile_path.exists():
                        log(f'[{self.__class__.__name__}::stop] Missing camera profile for {p.camera_sn}: {p.profile_path}', 'warning')
                        continue
                    with open(p.profile_path, 'r') as f:
                        self.session_metadata['cam_profiles'][p.camera_sn] = json.load(f)
                    p.profile_path.unlink()
                profiles_root = self.system.fs.get_root() / 'profiles'
                if profiles_root.exists():
                    shutil.rmtree(profiles_root)

                if self.monitor_thread:
                    self.monitor_thread.join(timeout=5)

                self._save_session_metadata()
            finally:
                self.system.stop()
                self.finish_live_staging()

    def _save_session_metadata(self):
        """Save session metadata to JSON file"""
        metadata_path = self.system.fs.get_root() / 'session_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(self.state(), f, indent=2, default=str)
        log(f'[{self.__class__.__name__}::_save_session_metadata] Saved session metadata to {metadata_path}', 'debug')
        if self.system.nas_uploader is not None and self.system.nas_uploader.nas_fs is not None:
            if isinstance(self.system.nas_uploader.nas_fs, LocalFilesystem):
                self.system.nas_uploader.nas_fs.mkdir('caliscope')
                self.system.nas_uploader.nas_fs.store(str(metadata_path), str(metadata_path).replace(str(self.system.nas_uploader.local_root), str(self.system.nas_uploader.nas_root)))
            else:
                self.system.nas_uploader.nas_fss.upload_file(self.system.nas_uploader.nas_root, str(metadata_path), overwrite=False, create_parents=True, progress_bar=False)
            log(f'[{self.__class__.__name__}::_save_session_metadata] Uploaded session metadata to NAS', 'debug')

    @classmethod
    def capture_path(cls, session_name: str) -> Path:
        """Generate standardized capture path with timestamp"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return PathUtils.out_path() / 'Captures' / f"{session_name}_{timestamp}"

    @classmethod
    def build_multisync_info(cls, ds_root: Path, cam_names: Union[List[str], Literal['all']] = 'all', max_clusters=100_000):
        is_raw = (ds_root / 'raw_color').exists()
        cam_root = (ds_root / 'raw_color') if is_raw else ds_root
        if cam_names == 'all':
            cam_names = sorted([d.name for d in cam_root.iterdir() if d.is_dir() and d.name != 'caliscope'], key=lambda name: int(name.split(' ')[0]))
        # collect timestamps and paths for each camera
        per_cam_ts = []
        total_frames = []
        for cam in cam_names:
            cam_dir = cam_root / cam
            ts_list = []
            paths = sorted(cam_dir.glob('*.jpg' if is_raw else '*.h5'), key=lambda path: int(path.stem.split('-')[0]))
            frame_count = 0
            for p in paths:
                if is_raw:
                    ts_list.append((int(p.stem.split('-')[0]), (p, p.stem, frame_count)))
                    frame_count += 1
                else:
                    with h5py.File(p, 'r') as f:
                        keys = sorted(f['color'].keys(), key=lambda x: float(x))
                    for k in keys:
                        ts_list.append((int(float(k)), (p, k, frame_count)))
                        frame_count += 1
            per_cam_ts.append(ts_list)
            total_frames.append(frame_count)
        # perform multi-camera synchronization
        clusters = []
        unflushed = []
        for cam_name, ts_list in zip(cam_names, per_cam_ts):
            cam_idx = int(cam_name.split(' ')[0].replace('orbbec/cam', '').replace('sony', '13').replace('apple', '14'))
            for ts, info in ts_list:
                if not clusters:
                    clusters.append({'min_ts': ts, 'max_ts': ts, 'members': {cam_idx: info}, 'flushed': False})
                    unflushed.append(0)
                    continue
                last_idx = len(clusters) - 1
                last = clusters[last_idx]
                if ts > last['max_ts'] + 10:
                    cutoff = ts - 10
                    to_flush = [i for i in unflushed if clusters[i]['max_ts'] < cutoff]
                    for i in sorted(to_flush):
                        unflushed.remove(i)
                        clusters[i]['flushed'] = True
                    clusters.append({'min_ts': ts, 'max_ts': ts, 'members': {cam_idx: info}, 'flushed': False})
                    unflushed.append(len(clusters) - 1)
                else:
                    if (last['min_ts'] - 10) <= ts <= (last['max_ts'] + 10):
                        last['members'][cam_idx] = info
                        if ts < last['min_ts']:
                            last['min_ts'] = ts
                        if ts > last['max_ts']:
                            last['max_ts'] = ts
                    else:
                        placed = False
                        for i in range(last_idx - 1, -1, -1):
                            cl = clusters[i]
                            if cam_idx in cl['members']:
                                continue
                            if (cl['min_ts'] - 10) <= ts <= (cl['max_ts'] + 10):
                                cl['members'][cam_idx] = info
                                if ts < cl['min_ts']:
                                    cl['min_ts'] = ts
                                if ts > cl['max_ts']:
                                    cl['max_ts'] = ts
                                placed = True
                                break
                        if not placed:
                            insert_i = bisect_right([c['min_ts'] for c in clusters], ts)
                            clusters.insert(insert_i, {'min_ts': ts, 'max_ts': ts, 'members': {cam_idx: info}, 'flushed': False})
                            unflushed = [u + 1 if u >= insert_i else u for u in unflushed] + [insert_i]
        with open(ds_root / 'multi_sync.info', 'wb') as f:
            cnt = 0
            for cl in clusters:
                f.write(struct.pack('QQI', int(cl['min_ts']), int(cl['max_ts']), len(cl['members'])))
                for cam in sorted(cl['members'].keys()):
                    p, ts_val, write_idx = cl['members'][cam]
                    # print('write_idx', write_idx, 'ts_val', ts_val, 'cam', cam, 'p', p)
                    f.write(struct.pack('IQQ', int(cam), int(ts_val), int(write_idx)))
                cnt += 1
                if cnt >= max_clusters:
                    break

    @classmethod
    def load_multisync_info(cls, ds_root: Path, cam_names: Union[List[str], Literal['all']] = 'all') -> List[Dict[str, Union[int, Dict[int, Tuple[Path, str, int]]]]]:
        """Load multi-sync info from file"""
        if not (ds_root / 'multi_sync.info').exists():
            raise FileNotFoundError(f"Multi-sync info not found at {ds_root}. Please build it first using `build_multisync_info`.")

        is_raw = (ds_root / 'raw_color').exists()
        cam_root = (ds_root / 'raw_color') if is_raw else ds_root
        all_cam_names_int = sorted([int(d.name.split(' ')[0].replace('orbbec/cam', '').replace('sony', '13').replace('apple', '14'))
                                    for d in cam_root.iterdir() if d.is_dir() and d.name != 'caliscope'])
        cam_names_int = [cam_name.split(' ')[0].replace('orbbec/cam', '').replace('sony', '13').replace('apple', '14')
                         for cam_name in cam_names] if cam_names != 'all' else all_cam_names_int
        if cam_names == 'all':
            cam_names = sorted([d.name for d in cam_root.iterdir() if d.is_dir() and d.name != 'caliscope'], key=lambda name: int(name.split(' ')[0]))
        metadata_size = struct.calcsize('QQI')  # min_ts, max_ts, num_cams
        per_cam_data_size = struct.calcsize('IQQ')  # cam_idx, ts, write_idx
        color_paths = {
            cam_name_int: sorted(list((cam_root / cam_name).glob('*.jpg')), key=lambda p: int(p.stem))
            for cam_name, cam_name_int in zip(cam_names, cam_names_int)
        }
        depth_paths = {
            cam_name_int: sorted(list((ds_root / 'raw_depth' / cam_name).glob('*.npy')), key=lambda p: int(p.stem))
            for cam_name, cam_name_int in zip(cam_names, cam_names_int)
        }
        cluster_records = []
        with open(ds_root / 'multi_sync.info', 'rb') as f:
            while True:
                metadata_packed = f.read(metadata_size)
                if not metadata_packed:
                    break
                min_ts, max_ts, num_cams = struct.unpack('QQI', metadata_packed)
                if num_cams == 0:
                    continue
                members = {
                    cam_idx: (None, None)
                    for cam_idx in all_cam_names_int
                }
                found_cam_names_int = []
                for i in range(num_cams):
                    cam_idx, ts_val, write_idx = struct.unpack('IQQ', f.read(per_cam_data_size))
                    if cam_idx in color_paths:
                        if is_raw:
                            members[cam_idx] = color_paths[cam_idx][write_idx], depth_paths[cam_idx][write_idx] if len(depth_paths[cam_idx]) > write_idx else None
                        else:
                            members[cam_idx] = ts_val, write_idx
                        found_cam_names_int.append(cam_idx)
                if sorted(found_cam_names_int) == sorted(cam_names_int):
                    cluster_records.append(dict(sorted(members.items(), key=lambda x: int(x[0]))))
        return cluster_records  # {<cam_idx_int>: (<color_path>, <depth_path>)}

    # noinspection PyUnresolvedReferences


class SyncedSession:
    """
    Builds the Celery processing pipeline (download, synchronize, calibrate, preprocess, reconstruct) of one capture.

    A session is normally looked up by name in the capture workbook and read from the NAS. Use
    :meth:`SyncedSession.from_capture` to process a capture folder on the local disk instead.

    Parameters
    ----------
    session_name : str
        Session name, as in the capture workbook.
    excel_sheet : str, optional
        Workbook sheet the session belongs to. It also names the NAS and cache folders (``Captures_<sheet>``).
    excel_file_path : Union[str, Path], optional
        Path to the capture workbook.
    capture_path : Union[str, Path], optional
        Local capture folder (``out/Captures/<capture>``). When given, the workbook and the NAS are not used.
    """

    LOCAL_CAPTURES_DIR = 'Captures_Local'

    def __init__(self, session_name: str, excel_sheet: str = 'Apr_May 2025', excel_file_path: Optional[Union[str, Path]] = 'Capture Sessions.xls', capture_path: Optional[Union[str, Path]] = None):
        self.session_name = session_name
        self.excel_sheet = excel_sheet
        self.excel_file_path = Path(excel_file_path) if excel_file_path is not None else None
        self.is_local = capture_path is not None
        if self.is_local:
            capture_path = Path(capture_path).absolute()
            assert (capture_path / 'session_metadata.json').is_file(), f"{capture_path} is not a capture folder (session_metadata.json is missing)."
            self.orbbec_id = capture_path.name
            self.nas_root = self.nas_cache_root = capture_path.parent
            self.nas_path = capture_path
            self.excel_data = self._session_row_from_metadata()
            captures_dir = self.LOCAL_CAPTURES_DIR
        else:
            self.excel_data = ExcelUtils.get_session_data(session_name, sheet=self.excel_sheet, excel_file_path=self.excel_file_path)
            self.orbbec_id = self.excel_data['Session ID']
            captures_dir = f'Captures_{excel_sheet.replace(" ", "_")}'
            self.nas_root = PathUtils.nas_path() / captures_dir
            self.nas_path = self.nas_root / 'Orbbec_Fempto_Bolt' / self.orbbec_id
            self.nas_cache_root = PathUtils.nas_cache_path() / captures_dir
        assert self.nas_path.exists(), f"Capture path {self.nas_path} does not exist. Please check the session name and NAS configuration."
        self.nas_storage_type = 'raw' if (self.nas_path / 'raw_color').exists() else 'h5'

        self.nas_cache_storage_type = env_get('NAS_CACHE_STORE_AS', 'h5')
        assert self.nas_cache_storage_type == 'h5', f"Only 'h5' storage type is supported for NAS_CACHE. Selected type: {self.nas_cache_storage_type}."

        self.capturestudio_cache_root = PathUtils.capturestudio_cache_path() / captures_dir
        self.capturestudio_cache_path = self.capturestudio_cache_root / self.session_name
        self.capturestudio_cache_storage_type = env_get('CAPTURESTUDIO_CACHE_STORE_AS', 'raw')
        assert self.capturestudio_cache_storage_type == 'raw', f"Only 'raw' storage type is supported for CAPTURESTUDIO_CACHE. Selected type: {self.capturestudio_cache_storage_type}."

        self._pipeline = Pipeline(stages=[])
        self._celery_pipeline: Optional[chain] = None

    @classmethod
    def local_cache_path(cls, capture_path: Union[str, Path], session_name: Optional[str] = None) -> Path:
        """
        CaptureStudio cache folder of a local capture.

        Parameters
        ----------
        capture_path : Union[str, Path]
            The capture folder.
        session_name : str, optional
            Name of the session in the cache. Defaults to the capture folder name.

        Returns
        -------
        Path
            e.g. $CAPTURESTUDIO_CACHE/Captures_Local/<capture folder name>.
        """
        return PathUtils.capturestudio_cache_path() / cls.LOCAL_CAPTURES_DIR / (session_name or Path(capture_path).name)

    @classmethod
    def from_capture(cls, capture_path: Union[str, Path], session_name: Optional[str] = None) -> 'SyncedSession':
        """
        Process a capture folder straight from the local disk, without the NAS or the capture workbook.

        Parameters
        ----------
        capture_path : Union[str, Path]
            Capture folder written by ``capture/session.py``, e.g. ``out/Captures/l5_d5_c5_synced_@10_12_2026_10_00_00``.
        session_name : str, optional
            Name of the session in the CaptureStudio cache. Defaults to the capture folder name.

        Returns
        -------
        SyncedSession
        """
        return cls(session_name=session_name or Path(capture_path).name, excel_sheet=cls.LOCAL_CAPTURES_DIR, excel_file_path=None, capture_path=capture_path)

    @property
    def session_metadata(self) -> dict:
        if not hasattr(self, '_session_metadata'):
            with open(self.nas_path / 'session_metadata.json', 'r') as f:
                self._session_metadata = json.load(f)
        return self._session_metadata

    def _session_row_from_metadata(self):
        """
        Workbook row equivalent of a local capture, built from its ``session_metadata.json``.

        Returns
        -------
        pd.Series
            The workbook columns the pipeline reads: Session Name, Session ID, Subject and Color FPS.
        """
        import pandas as pd
        metadata = self.session_metadata
        return pd.Series({
            'Session Name': self.session_name,
            'Session ID': self.orbbec_id,
            'Subject': metadata['session_metadata'].get('performer_name') or self.session_name,
            'Color FPS': metadata['system'].get('color_fps') or 30,
        })

    @property
    def nas_cam_folders(self) -> List[Path]:
        """
        Camera folders of the capture (``"<index> (<serial>)"``), sorted by camera index.

        Returns
        -------
        List[Path]
        """
        root = self.nas_path if self.nas_storage_type == 'h5' else self.nas_path / 'raw_color'
        return sorted([item for item in root.iterdir() if item.is_dir() and not item.name.startswith('_') and item.name not in ['caliscope']],
                      key=lambda x: PathUtils.cam_index(x.name))

    @property
    def staged_cam_folders(self) -> List[Path]:
        """
        Camera folders of the capture, restricted to the cameras present in the CaptureStudio cache once anything has
        been staged there.

        Returns
        -------
        List[Path]
        """
        if not (self.capturestudio_cache_path / 'orbbec').exists():
            return self.nas_cam_folders
        return [item for item in self.nas_cam_folders if self.cam_dir(item.name).exists()]

    def cam_dir(self, nas_cam_name: str) -> Path:
        """
        Folder of a camera in the session's CaptureStudio cache.

        Parameters
        ----------
        nas_cam_name : str
            Camera folder name, e.g. "001 (CL8K14100HK)".

        Returns
        -------
        Path
            e.g. $CAPTURESTUDIO_CACHE/Captures_Apr_May_2025/Thanos_2_Perf_1/orbbec/cam01.
        """
        return cam_cache_path(self.capturestudio_cache_path, nas_cam_name)

    def cam_has_depth(self, nas_cam_name: str) -> bool:
        """
        Whether a camera recorded depth. This is read from the capture's camera profiles, so it is known before the
        camera is staged in the CaptureStudio cache.

        Parameters
        ----------
        nas_cam_name : str
            Camera folder name, e.g. "001 (CL8K14100HK)".

        Returns
        -------
        bool
        """
        serial = PathUtils.cam_serial(nas_cam_name)
        cam_profiles = self.session_metadata.get('session_metadata', {}).get('cam_profiles', {})
        if serial in cam_profiles:
            return 'depth' in cam_profiles[serial]
        depth_dir = self.cam_dir(nas_cam_name) / 'depth'
        return depth_dir.exists() and any(depth_dir.iterdir())

    def download_from_nas(self, force: bool = False) -> 'SyncedSession':
        """
        Downloads the session data from NAS to the local NAS cache path, on a camera-by-camera basis.
        This method assumes that the NAS path and cache path are correctly set.
        This method does not submit any tasks to the Celery queue, it only appends the tasks to the Celery pipeline.

        Parameters
        ----------
        force : bool
            If True, forces the download even if the data already exists in the cache.
        """
        if not self.nas_cache_root.exists():
            self.nas_cache_root.mkdir(parents=True, exist_ok=True)

        # Get all cameras
        nas_cam_folders = self.nas_cam_folders
        if not nas_cam_folders:
            raise FileNotFoundError(f"No camera folders found for session {self.session_name} at {self.nas_path}")

        session_metadata_file_nas = self.nas_path / 'session_metadata.json'
        session_metadata_file_nas_cache = self.nas_cache_root / 'Orbbec_Fempto_Bolt' / self.orbbec_id / 'session_metadata.json'
        if not session_metadata_file_nas.is_file():
            raise FileNotFoundError(f"Capture metadata not found: {session_metadata_file_nas}")
        if not self.is_local and (force or not session_metadata_file_nas_cache.exists()):
            session_metadata_file_nas_cache.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(session_metadata_file_nas, session_metadata_file_nas_cache)

        live_staged_path = self.local_cache_path(self.nas_path)
        if self.is_local and live_staged_path != self.capturestudio_cache_path and live_staged_path.is_dir() and not self.capturestudio_cache_path.exists():
            self.capturestudio_cache_path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(live_staged_path, self.capturestudio_cache_path)
            log(f"[{self.session_name}::download_from_nas] Using the frames staged during capture from {live_staged_path}", 'info')

        # Per-cam download worker
        download_tasks = []
        for nas_cam_folder in nas_cam_folders:
            nas_cam_name = nas_cam_folder.name
            cam_dir = self.cam_dir(nas_cam_name)
            staged_before_markers = any((cam_dir / 'color').glob('*.jpg')) and (cam_dir / 'parameters').is_dir() and (cam_dir.parent / 'session_metadata.json').is_file()
            already_staged = staged_marker(self.capturestudio_cache_path, nas_cam_name).exists() or staged_before_markers
            if already_staged and not force:
                log(f"[{self.session_name}::download_from_nas] Camera {PathUtils.cache_cam_name(nas_cam_name)} already exists in {self.capturestudio_cache_path}. Skipping download.", 'debug')
                continue

            download_tasks.append(
                TaskSpec(
                    name='download.download_from_nas',
                    kwargs=dict(
                        nas_root=str(self.nas_root),
                        orbbec_id=self.orbbec_id,
                        cam_name=nas_cam_name,
                        capturestudio_cache_root=str(self.capturestudio_cache_path),
                        nas_cache_root=str(self.nas_cache_root),
                        force=force,
                    )
                )
            )

        if download_tasks:
            download_stage = Stage(
                name='download_from_nas',
                parts=download_tasks
            )
            self._pipeline.stages.append(download_stage)
        return self

    def synchronize(self, trim_start_frame: Optional[int] = None, trim_total_frames: Optional[int] = None, force: bool = False) -> 'SyncedSession':
        should_sync = True
        if (self.capturestudio_cache_path / 'orbbec').exists():
            color_counts = []
            depth_counts = []
            cam_dir_names = []
            for cam_dir in [d for d in (self.capturestudio_cache_path / 'orbbec').iterdir() if d.is_dir() and d.name.startswith('cam')]:
                cam_dir_names.append(cam_dir.name)
                color_counts.append(
                    len(list((cam_dir / 'color').glob('*.jpg')))
                )
                if (cam_dir / 'depth').exists():
                    depth_count = max(len(list((cam_dir / 'depth').glob('*.npy'))), len(list((cam_dir / 'depth').glob('*.png'))))
                    if depth_count > 0:
                        depth_counts.append(
                            depth_count
                        )
            local_should_sync = False
            if any(c != color_counts[0] for c in color_counts):
                log(f"[{self.session_name}::synchronize] Color frames count mismatch across cameras: {dict(zip(cam_dir_names, color_counts))}. Re-syncing...", 'warning')
                local_should_sync = True
            if depth_counts and any(d != depth_counts[0] for d in depth_counts):
                log(f"[{self.session_name}::synchronize] Depth frames count mismatch across cameras: {dict(zip(cam_dir_names, depth_counts))}. Re-syncing...", 'warning')
                local_should_sync = True
            if depth_counts and any(d != c for d, c in zip(depth_counts, color_counts)):
                log(f"[{self.session_name}::synchronize] Depth frames count mismatch with color frames: {dict(zip(cam_dir_names, zip(depth_counts, color_counts)))}. Re-syncing...", 'warning')
                local_should_sync = True
            should_sync = local_should_sync

            local_should_generate_multiview_videos = False
            if not (self.capturestudio_cache_path / 'orbbec' / 'multiview_color.mp4').exists() or not (self.capturestudio_cache_path / 'orbbec' / 'multiview_depth.mp4').exists():
                log(f"[{self.session_name}::synchronize] Multiview videos do not exist. Will generate them.", 'debug')
                local_should_generate_multiview_videos = True
            should_generate_multiview_videos = local_should_generate_multiview_videos

            if not should_sync and not should_generate_multiview_videos and not force:
                log(f"[{self.session_name}::synchronize] All cameras are synchronized and videos generated. Skipping synchronization.", 'info')
                return self

        multiview_video_generation_tasks = GroupSpec(
            parts=[
                TaskSpec(
                    name='synchronization.generate_multiview_video',
                    kwargs=dict(
                        capturestudio_cache_root=str(self.capturestudio_cache_path),
                        modality='color',
                    ),
                ),
                TaskSpec(
                    name='synchronization.generate_multiview_video',
                    kwargs=dict(
                        capturestudio_cache_root=str(self.capturestudio_cache_path),
                        modality='depth',
                        which_depth='depth',
                        depth_format='npy' if self.nas_storage_type == 'raw' else 'png'
                    ),
                )
            ]
        )

        sync_tasks = []
        if should_sync:
            sync_tasks.append(
                TaskSpec(
                    name='synchronization.synchronize_frames',
                    kwargs=dict(
                        capturestudio_cache_root=str(self.capturestudio_cache_path),
                        excel_sheet=self.excel_sheet,
                        excel_file_path=str(self.excel_file_path) if self.excel_file_path is not None else None,
                    )
                )
            )
        if trim_start_frame is not None:
            assert trim_total_frames is not None and trim_start_frame > 0 and trim_total_frames > 0
            sync_tasks.append(
                TaskSpec(
                    name='synchronization.trim_frames',
                    kwargs=dict(
                        capturestudio_cache_root=str(self.capturestudio_cache_path),
                        start_frame=trim_start_frame,
                        total_frames=trim_total_frames,
                    )
                )
            )
        sync_tasks.append(multiview_video_generation_tasks)

        sync_stage = Stage(
            name='synchronize',
            parts=[ChainSpec(parts=sync_tasks) if len(sync_tasks) > 1 else sync_tasks[0]],
        )
        self._pipeline.stages.append(sync_stage)
        return self

    def calibrate(self, calibration_method: Literal['hslu', 'caliscope'], start_offset: int = 0, total_frames: int = -1, rotate: Optional[Literal['90_CLOCKWISE', '90_COUNTERCLOCKWISE', '180']] = None, board_square_size_cm: Optional[float] = None) -> 'SyncedSession':
        """
        Add the calibration stages: board corner detection on the synchronized frames, then the camera poses.

        Both methods keep the factory intrinsics and write ``__calib__/<method>/camera_array.toml``, which
        reconstruction reads.

        Parameters
        ----------
        calibration_method : Literal['hslu', 'caliscope']
            "hslu" lifts the corners to 3D with depth, so every camera must record depth. "caliscope" uses the 2D
            corners only. Case is ignored.
        start_offset : int, optional
            Unused, kept for older callers.
        total_frames : int, optional
            Unused, kept for older callers.
        rotate : Literal['90_CLOCKWISE', '90_COUNTERCLOCKWISE', '180'], optional
            Not supported by Caliscope calibration; ignored by HSLU calibration.
        board_square_size_cm : float, optional
            Measured square size of the printed board in centimeters, if not recorded at capture time or to correct it.

        Returns
        -------
        SyncedSession
        """
        calibration_method = calibration_method.lower()
        if calibration_method == 'caliscope':
            if rotate is not None:
                raise NotImplementedError('Caliscope calibration does not support rotated captures')
            corner_tasks = []
            all_corner_2d_dirs = []
            for nas_cam_folder in self.staged_cam_folders:
                cam_dir = self.cam_dir(nas_cam_folder.name)
                corner_tasks.append(
                    TaskSpec(
                        name='calibration.detect_corners_2d',
                        kwargs=dict(
                            color_dir=str(cam_dir / 'color'),
                            session_metadata_path=str(self.capturestudio_cache_path / 'orbbec' / 'session_metadata.json'),
                            out_dir=str(cam_dir / 'color_corners_partial'),
                            total_detections=-1,
                            board_square_size_cm=board_square_size_cm,
                            min_corners=6,
                        )
                    )
                )
                all_corner_2d_dirs.append(str(cam_dir / 'color_corners_partial'))
            self._pipeline.stages.append(Stage(name='preprocess_for_calibration', parts=corner_tasks))
            self._pipeline.stages.append(
                Stage(
                    name='calibrate_caliscope',
                    parts=[
                        TaskSpec(
                            name='calibration.calibrate_caliscope',
                            args=all_corner_2d_dirs,
                            kwargs=dict(
                                out_dir=str(self.capturestudio_cache_path / '__calib__' / 'caliscope'),
                                force=False,
                            )
                        )
                    ]
                )
            )

        elif calibration_method == 'hslu':
            all_cam_tasks = []
            all_corner_3d_dirs = []
            for nas_cam_folder in self.nas_cam_folders:
                nas_cam_name = nas_cam_folder.name
                cam_dir = self.cam_dir(nas_cam_name)

                has_depth = self.cam_has_depth(nas_cam_name)
                assert has_depth, 'For our calibration method to work all cameras need to record depth! Stay tuned for updates to support mixed recording modes.'
                header = GroupSpec(
                    parts=[
                        TaskSpec(
                            name='preprocessing.depth.align_depth_to_color',
                            kwargs=dict(
                                depth_dir=str(cam_dir / 'depth'),
                                out_dir=str(cam_dir / 'depth_aligned'),
                                parameters_dir=str(cam_dir / 'parameters'),
                                start_offset=0,
                                total_frames=-1,
                                depth_format='png'
                            )
                        ),
                        TaskSpec(
                            name='calibration.detect_corners_2d',
                            kwargs=dict(
                                color_dir=str(cam_dir / 'color'),
                                session_metadata_path=str(self.capturestudio_cache_path / 'orbbec' / 'session_metadata.json'),
                                out_dir=str(cam_dir / 'color_corners'),
                                total_detections=-1,
                                board_square_size_cm=board_square_size_cm,
                            )
                        )
                    ]
                )
                body = TaskSpec(
                    name='calibration.lift_corners_3d',
                    kwargs=dict(
                        corners_dir=str(cam_dir / 'color_corners'),
                        depth_dir=str(cam_dir / 'depth_aligned'),
                        parameters_dir=str(cam_dir / 'parameters'),
                        out_dir=str(cam_dir / 'corners_3d'),
                    )
                )
                cam_tasks = ChordSpec(
                    header=header,
                    body=body
                )
                all_cam_tasks.append(cam_tasks)
                all_corner_3d_dirs.append(str(cam_dir / 'corners_3d'))

            pre_calibration_stage = Stage(
                name='preprocess_for_calibration',
                parts=all_cam_tasks
            )
            self._pipeline.stages.append(pre_calibration_stage)

            calibration_stage = Stage(
                name='calibrate_hslu',
                parts=[
                    TaskSpec(
                        name='calibration.calibrate_hslu',
                        args=all_corner_3d_dirs,
                        kwargs=dict(
                            out_dir=str(self.capturestudio_cache_path / '__calib__' / 'hslu'),
                            min_cams_per_cluster=3,
                            min_clusters=1,
                            force=False,
                            rotate=rotate
                        )
                    )
                ]
            )
            self._pipeline.stages.append(calibration_stage)

        else:
            raise NotImplementedError(f"Calibration method {calibration_method} not implemented")

        return self

    def preprocess(self, rotate: Optional[Literal['90_COUNTERCLOCKWISE', '90_CLOCKWISE', '180']] = None, interactive_annotation: bool = False) -> 'SyncedSession':
        if rotate is not None:
            assert rotate in ['90_COUNTERCLOCKWISE', '90_CLOCKWISE', '180'], f"Invalid rotate value: {rotate}. Must be one of '90_COUNTERCLOCKWISE', '90_CLOCKWISE', '180'."

        all_cam_tasks = []
        for nas_cam_folder in self.staged_cam_folders:
            nas_cam_name = nas_cam_folder.name
            cam_dir = self.cam_dir(nas_cam_name)
            mask_generation_tasks = ChainSpec(
                parts=[
                    TaskSpec(
                        name='preprocessing.color.generate_video',
                        kwargs=dict(
                            cam_color_dir=str(cam_dir / 'color'),
                            start_offset=0,
                            total_frames=-1,
                            fps=30,
                        )
                    ),
                    TaskSpec(
                        name='preprocessing.color.compute_segmentation_mask',
                        kwargs=dict(
                            cam_color_dir=str(cam_dir / 'color'),
                            out_dir=str(cam_dir / 'mask'),
                            start_offset=0,
                            total_frames=-1,
                            rotate=rotate,
                        )
                    )
                ]
            )

            has_depth = self.cam_has_depth(nas_cam_name)
            if has_depth:
                header = GroupSpec(
                    parts=[
                        mask_generation_tasks,
                        TaskSpec(
                            name='preprocessing.depth.align_depth_to_color',
                            kwargs=dict(
                                depth_dir=str(cam_dir / 'depth'),
                                out_dir=str(cam_dir / 'depth_aligned'),
                                parameters_dir=str(cam_dir / 'parameters'),
                                start_offset=0,
                                total_frames=-1,
                                depth_format='png'
                            )
                        )
                    ]
                )
                body = GroupSpec(
                    parts=[
                        TaskSpec(
                            name='preprocessing.depth.filter_depth',
                            kwargs=dict(
                                filter_type='bilateral_spatial',
                                depth_dir=str(cam_dir / 'depth_aligned'),
                                color_dir=str(cam_dir / 'color'),
                                mask_dir=str(cam_dir / 'mask'),
                                out_dir=str(cam_dir / 'depth_filtering_bilateral_spatial'),
                                start_offset=0,
                                total_frames=-1,
                                depth_format='png'
                            )
                        ),
                        ChainSpec(
                            parts=[
                                TaskSpec(
                                    name='preprocessing.color.compute_optical_flow',
                                    kwargs=dict(
                                        cam_color_dir=str(cam_dir / 'color'),
                                        out_dir_bwd=str(cam_dir / 'flow_bwd'),
                                        start_offset=0,
                                        total_frames=-1,
                                        which='bwd',
                                        rotate=rotate,
                                    )
                                ),
                                TaskSpec(
                                    name='preprocessing.depth.filter_depth',
                                    kwargs=dict(
                                        filter_type='bilateral_temporal',
                                        depth_dir=str(cam_dir / 'depth_aligned'),
                                        color_dir=str(cam_dir / 'color'),
                                        mask_dir=str(cam_dir / 'mask'),
                                        out_dir=str(cam_dir / 'depth_filtering_bilateral_temporal'),
                                        flow_dir=str(cam_dir / 'flow_bwd'),
                                        start_offset=0,
                                        total_frames=-1,
                                        depth_format='png'
                                    )
                                ),
                            ]
                        )
                    ]
                )
                cam_tasks = ChordSpec(
                    header=header,
                    body=body
                )
            else:
                cam_tasks = mask_generation_tasks

            all_cam_tasks.append(cam_tasks)

        if interactive_annotation:
            interactive_segmentation_task = TaskSpec(
                name='preprocessing.color.interactively_annotate',
                kwargs=dict(
                    session_path=str(self.capturestudio_cache_path),
                )
            )
            all_cam_tasks = [
                ChainSpec(
                    parts=[interactive_segmentation_task, GroupSpec(parts=all_cam_tasks)],
                )
            ]

        preprocessing_stage = Stage(
            name='preprocess',
            parts=all_cam_tasks
        )
        self._pipeline.stages.append(preprocessing_stage)
        return self

    def check_cameras_unmoved(self, calibration_session_name: str, max_shift_px: float = 10.0) -> Dict[str, Optional[float]]:
        """
        Warn when a camera moved between the calibration session and this one.

        A camera that is bumped after calibration keeps its old pose in the calibration, so its point cloud no longer
        lines up with the others and the reconstruction jumps when the view switches cameras. Each camera's first color
        frame in both sessions is compared, and the background shift is measured.

        Parameters
        ----------
        calibration_session_name : str
            The calibration session, as found in the CaptureStudio cache.
        max_shift_px : float, optional
            Largest background shift, in pixels, that still counts as unmoved.

        Returns
        -------
        Dict[str, Optional[float]]
            The shift in pixels per camera folder name, or None where it could not be measured.
        """
        import cv2
        import numpy as np
        from utils.misc import estimate_view_shift_px
        calibration_dir = self.capturestudio_cache_root / calibration_session_name / 'orbbec'
        shifts = {}
        for cam_dir in sorted((self.capturestudio_cache_path / 'orbbec').glob('cam*')):
            frames = sorted((cam_dir / 'color').glob('*.jpg'))
            calibration_frames = sorted((calibration_dir / cam_dir.name / 'color').glob('*.jpg'))
            if not frames or not calibration_frames:
                log(f"[{self.session_name}::check_cameras_unmoved] {cam_dir.name}: no color frames in both sessions yet, cannot check whether it moved since {calibration_session_name}", 'debug')
                continue
            shift = estimate_view_shift_px(cv2.imread(str(calibration_frames[0]), cv2.IMREAD_GRAYSCALE), cv2.imread(str(frames[0]), cv2.IMREAD_GRAYSCALE))
            shifts[cam_dir.name] = shift
            if shift is not None and shift > max_shift_px:
                intrinsics_path = cam_dir / 'parameters' / 'color_intri.npy'
                degrees = f" (~{np.degrees(np.arctan(shift / np.load(intrinsics_path)[0, 0])):.1f} deg)" if intrinsics_path.exists() else ''
                log(f"[{self.session_name}] {cam_dir.name} moved by {shift:.0f} px{degrees} since calibration {calibration_session_name}. Its point cloud will not line up with the other cameras; record a new calibration.", 'warning')
        return shifts

    def reconstruct(self, calibration_session_name: str, start_frame: int, total_frames: int, cam_idx: List[int], orbit_type: Literal['audience', 'interpolated'], force: bool = False, rotate: Optional[Literal['90_COUNTERCLOCKWISE', '90_CLOCKWISE', '180']] = None, camera_orbit_velocity: float = 0.3, save_ply: bool = False) -> 'SyncedSession':
        if total_frames == 0:
            log(f"[{self.session_name}::reconstruct] Total frames is 0. Skipping reconstruction.", 'warning')
            return self

        self.check_cameras_unmoved(calibration_session_name)
        recon_types, depth_sources = ['pcd', 'gs'], ['bilateral_temporal']
        all_tasks = []
        for recon_type in recon_types:
            for depth_source in depth_sources:
                reconstruction_task = TaskSpec(
                    name=f'reconstruction.{recon_type}_reconstruction',
                    kwargs=dict(
                        capturestudio_cache_root=str(self.capturestudio_cache_path),
                        calibration_session_name=calibration_session_name,
                        depth_source=depth_source,
                        start_frame=start_frame,
                        total_frames=total_frames,
                        cam_idx=cam_idx,
                        excel_data=self.excel_data.to_dict(),
                        force=force,
                        rotate=rotate,
                        orbit_type=orbit_type,
                        camera_orbit_velocity=camera_orbit_velocity,
                        save_ply=save_ply
                    )
                )
                teaser_task = TaskSpec(
                    name='reconstruction.generate_teaser_video',
                    kwargs=dict(
                        capturestudio_cache_root=str(self.capturestudio_cache_path),
                        recon_type=recon_type,
                        depth_source=depth_source,
                        disparity_estimator_model='raftstereo',
                        start_frame=start_frame,
                        total_frames=total_frames,
                        force=force
                    )
                )
                branch_tasks = ChainSpec(parts=[reconstruction_task, teaser_task])
                all_tasks.append(branch_tasks)

        teaser_grid_task = TaskSpec(
            name='reconstruction.generate_teaser_grid_video',
            kwargs=dict(
                capturestudio_cache_root=str(self.capturestudio_cache_path),
                recon_types=recon_types,
                depth_sources=depth_sources,
                disparity_estimator_model='raftstereo',
                start_frame=start_frame,
                total_frames=total_frames,
                force=force,
            )
        )
        link_to_webapp_task = TaskSpec(
            name='reconstruction.link_to_webapp',
            kwargs=dict(
                capturestudio_cache_root=str(self.capturestudio_cache_path),
                webapp_public_root=str(PathUtils.results_path())
            )
        )
        reconstruction_stage = Stage(
            name='reconstruct',
            parts=[
                ChordSpec(
                    header=GroupSpec(parts=all_tasks),
                    body=GroupSpec(parts=[
                        teaser_grid_task,
                        link_to_webapp_task,
                    ])
                )
            ]
        )
        self._pipeline.stages.append(reconstruction_stage)
        return self

    def upload(self, delete_capturestudio_cache: bool = False, delete_nas_cache: bool = False) -> 'SyncedSession':
        if not self.nas_cache_root.exists():
            self.nas_cache_root.mkdir(parents=True, exist_ok=True)

        # Get all cameras
        nas_cam_folders = self.nas_cam_folders

        upload_tasks = []
        for nas_cam_folder in nas_cam_folders:
            nas_cam_name = nas_cam_folder.name
            upload_tasks.append(
                TaskSpec(
                    name='upload.upload_to_nas',
                    kwargs=dict(
                        capturestudio_cache_root=str(self.capturestudio_cache_path),
                        nas_cache_root=str(self.nas_cache_root),
                        nas_root=str(self.nas_root),
                        orbbec_id=self.orbbec_id,
                        cam_name=nas_cam_name,
                        delete_capturestudio_cache=delete_capturestudio_cache,
                        delete_nas_cache=delete_nas_cache,
                    )
                )
            )

        if upload_tasks:
            upload_stage = Stage(
                name='upload_to_nas',
                parts=upload_tasks
            )
            self._pipeline.stages.append(upload_stage)
        return self

    def export_tasks_graph(self, export_path: Union[Path, str, Literal['auto']] = 'auto', export_format: Literal['svg', 'pdf', 'png'] = 'pdf') -> 'SyncedSession':
        if export_path == 'auto':
            export_path = self.capturestudio_cache_path / f'pipeline_{datetime.now().strftime("%d_%m_%Y__%H_%M_%S")}.{export_format}'
        self._pipeline.to_svg(svg_path=export_path)
        return self

    def to_celery(self, export_graph: bool = False, export_format: Literal['svg', 'pdf', 'png'] = 'pdf') -> 'SyncedSession':
        if not self._pipeline.stages:
            raise ValueError("Pipeline has no stages. Please add tasks before submitting.")

        if export_graph:
            self.export_tasks_graph(export_path='auto', export_format=export_format)

        from tasks import app
        app.loader.import_default_modules()
        self._celery_pipeline = self._pipeline.to_celery(app=app)
        return self

    def submit(self) -> AsyncResult:
        """
        Submits the pipeline to the Celery queue and returns the AsyncResult.
        This method will compile the pipeline to a Celery signature and submit it.
        """
        if self._celery_pipeline is None:
            raise ValueError("Pipeline has not been converted to Celery signature. Please call `to_celery()` before submitting.")

        result = self._celery_pipeline.apply_async()
        log(f"[{self.session_name}] Submitted pipeline with ID {result.id}.", 'info')
        self.link_outputs()
        return result

    def link_outputs(self) -> Path:
        """
        Link the session's cache folder into ``out/ProcessedCaptures``, next to ``out/Captures``, so its outputs are easy
        to find.

        An existing link is pointed at the current cache folder; a real file or folder with the same name is left alone.

        Returns
        -------
        Path
            The link, ``out/ProcessedCaptures/<session name>``.
        """
        link = PathUtils.out_path() / 'ProcessedCaptures' / self.session_name
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            link.unlink()
        if link.exists():
            log(f"[{self.session_name}::link_outputs] {link} exists and is not a link; outputs are in {self.capturestudio_cache_path}", 'warning')
            return link
        link.symlink_to(self.capturestudio_cache_path, target_is_directory=True)
        log(f"[{self.session_name}] Outputs: {link} -> {self.capturestudio_cache_path}", 'info')
        return link

    def __repr__(self):
        return (f"SyncedSession(\n"
                f"\tsession_name={self.session_name},\n"
                f"\texcel_data={self.excel_data.to_dict()},\n"
                f"\tnas_root={self.nas_root},\n"
                f"\tnas_path={self.nas_path},\n"
                f"\tnas_storage_type={self.nas_storage_type},\n"
                f"\tnas_cache_root={self.nas_cache_root},\n"
                f"\tnas_cache_storage_type={self.nas_cache_storage_type},\n"
                f"\tcapturestudio_cache_root={self.capturestudio_cache_root},\n"
                f"\tcapturestudio_cache_path={self.capturestudio_cache_path},\n"
                f"\tcapturestudio_cache_storage_type={self.capturestudio_cache_storage_type}\n"
                f")")


@click.command()
@click.option(
    "--performer-name",
    prompt="Enter the name of the participant",
    help="The name of the participant.",
)
@click.option(
    "--performance-index",
    type=int,
    default=1,
    prompt="Enter the index of the performance",
    show_default=True,
    help="The index of the performance.",
)
@click.option(
    "--n-cameras",
    type=int,
    default=12,
    prompt="Total number of cameras",
    show_default=True,
    show_choices=True,
)
@click.option(
    "--n-depth-cameras",
    type=click.types.STRING,
    default="all",
    prompt="Number of depth cameras",
    show_default=True,
    help="Number of depth cameras used in the session.",
)
@click.option(
    "--primary-camera",
    type=click.Choice(["config", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "freerun"]),
    default="config",
    prompt="Primary camera (config: the one in c<N>.json, or freerun)",
    show_default=True,
    show_choices=True,
)
@click.option(
    "--is-calibration",
    type=click.Choice(["Yes", "No"], case_sensitive=False),
    default="No",
    prompt="Is this a calibration run?",
    show_default=True,
    show_choices=True,
    help="Whether this is a calibration run or not.",
)
@click.option(
    "--calibration-pattern",
    type=click.Choice(sorted(p.name for p in (PathUtils.resources_path() / 'calibration_patterns').iterdir() if p.is_dir())),
    default=DEFAULT_CALIBRATION_PATTERN,
    prompt="Printed board pattern (for calibration runs only)",
    show_default=True,
    show_choices=True,
)
@click.option(
    "--board-square-size-cm",
    type=click.types.STRING,
    default="None",
    prompt="Measured square size of the printed board in cm (required for calibration runs)",
    show_default=True,
    help="Side of one chessboard square, measured on the printed board.",
)
@click.option(
    "--storage-batch-size",
    type=int,
    default=30,
    prompt="Storage batch size",
    show_default=True,
    show_choices=True,
)
@click.option(
    "--buffer-slots",
    type=click.IntRange(min=1),
    default=64,
    prompt="Shared-memory frame slots per camera",
    show_default=True,
    help="Bounds the per-camera capture queue; lower this if /dev/shm is limited.",
)
@click.option(
    "--use-h5",
    type=click.Choice(["Yes", "No"], case_sensitive=False),
    default="Yes",
    prompt="Store batches using HDF5?",
    show_default=True,
    show_choices=True,
)
@click.option(
    "--color-resolution",
    type=click.Choice(["2160p", "1080p"]),
    default="2160p",
    prompt="Resolution of the color cameras",
    show_default=True,
    show_choices=True,
)
@click.option(
    "--color-fps",
    type=click.Choice(["30", "15"]),
    default="30",
    prompt="FPS of the color cameras",
    show_default=True,
    show_choices=True,
)
@click.option(
    "--depth-resolution",
    type=click.Choice(["576p", "1024p"]),
    default="576p",
    prompt="Resolution of the depth cameras",
    show_default=True,
    show_choices=True,
)
@click.option(
    "--depth-fps",
    type=click.Choice(["30", "15"]),
    default="30",
    prompt="FPS of the depth cameras",
    show_default=True,
    show_choices=True,
)
@click.option(
    "--sony-id",
    type=click.types.STRING,
    default="None",
    prompt="Sony ID",
    show_default=True,
)
@click.option(
    "--live-staging/--no-live-staging",
    default=True,
    show_default=True,
    help="Stage the HDF5 batches into the CaptureStudio cache while recording, so processing can start right away.",
)
def ask_session_info(performer_name, performance_index, n_cameras, n_depth_cameras, primary_camera, is_calibration, calibration_pattern, board_square_size_cm, storage_batch_size, buffer_slots, use_h5, color_resolution, color_fps, depth_resolution, depth_fps, sony_id, live_staging):
    click.echo("------------------------------------------------------------------------------")
    click.echo("Session Information:")
    click.echo(f"Performer's Name: {performer_name}")
    click.echo(f"Performance Index: {performance_index}")
    click.echo(f"Number of Cameras: {n_cameras}")
    click.echo(f"Number of Depth Cameras: {n_depth_cameras}")
    click.echo(f"Primary Camera: {primary_camera}" if primary_camera != "freerun" else "Using FREERUN mode for synchronization")
    click.echo(f"Calibration Run: {is_calibration}")
    is_calibration = is_calibration.lower() == "yes"
    n_depth_cameras = n_cameras if n_depth_cameras.lower() == "all" else int(n_depth_cameras)
    if not 0 <= n_depth_cameras <= n_cameras:
        raise click.ClickException(f"The number of depth cameras must be between 0 and {n_cameras}.")
    if is_calibration:
        try:
            board_square_size_cm = float(board_square_size_cm)
        except ValueError:
            board_square_size_cm = -1.0
        if board_square_size_cm <= 0:
            raise click.ClickException("Calibration runs need the square size measured on the printed board in cm (--board-square-size-cm).")
        click.echo(f"Printed Board: {calibration_pattern}, {board_square_size_cm} cm squares")
    click.echo(f"Storage Batch Size: {storage_batch_size}")
    click.echo(f"Shared-memory buffer slots per camera: {buffer_slots}")
    click.echo(f"Store using HDF5: {use_h5}")
    click.echo(f"Color Resolution: {color_resolution}")
    click.echo(f"Color FPS: {color_fps}")
    click.echo(f"Depth Resolution: {depth_resolution}")
    click.echo(f"Depth FPS: {depth_fps}")
    click.echo(f"Sony ID: {sony_id}")
    if depth_fps == "30" and depth_resolution == "1024p":
        raise click.ClickException(
            "30 FPS is not supported for 1024p depth resolution. Please select 15 FPS instead."
        )
    return dict(
        performer_name=performer_name,
        performance_index=performance_index,
        num_cameras=n_cameras,
        num_depth_cameras=n_depth_cameras,
        primary_camera=int(primary_camera) if primary_camera.isdigit() else None,
        freerun_mode=primary_camera.lower() == "freerun",
        is_calibration=is_calibration,
        calibration_pattern=calibration_pattern if is_calibration else None,
        board_square_size_cm=board_square_size_cm if is_calibration else None,
        storage_batch_size=int(storage_batch_size),
        num_mem_slots=buffer_slots,
        store_using_h5=use_h5.lower() == "yes",
        use_4k_color=color_resolution == "2160p",
        use_1k_depth=depth_resolution == "1024p",
        color_fps=int(color_fps),
        depth_fps=int(depth_fps),
        sync_color_fps_to_depth=int(color_fps) == int(depth_fps),
        sony_id=sony_id if sony_id.lower() != "none" else None,
        live_staging=live_staging,
    )


if __name__ == "__main__":
    # Get session information from user
    print('')
    print('------------------------------------------------------------------------------')
    user_info_ = ask_session_info(standalone_mode=False)
    session_kwargs_ = {k: v for k, v in user_info_.items() if k in ['is_calibration', 'calibration_pattern', 'board_square_size_cm', 'sony_id', 'performer_name', 'performance_index', 'live_staging']}
    system_kwargs_ = {k: v for k, v in user_info_.items() if k not in ['is_calibration', 'calibration_pattern', 'board_square_size_cm', 'live_staging']}
    print('------------------------------------------------------------------------------')
    # print(f"Session kwargs: {session_kwargs_}")
    # print(f"System kwargs: {system_kwargs_}")
    # exit(0)

    # Initialize system
    capture_system_ = CaptureSystem(
        # nas_root='/1-VoViCa/Captures_March_2025',  # use Synology API
        # nas_root=r'Z:\Captures_March_2025',  # use local filesystem to access NAS
        **system_kwargs_,
    )

    # Create session with live monitoring
    session_ = CaptureSession(
        capture_system_,
        live_monitor=True,
        **session_kwargs_,
    )

    # Start capture
    try:
        session_.start()
        log('Capture started - press Ctrl+C to stop...', 'info')
        # playsound(PathUtils.resources_path() / "audio" / "start.mp3", block=False)
        while not (failed := capture_system_.failed_processes()):
            time.sleep(1)
        log(f'Capture process(es) died: {", ".join(failed)}. Stopping the capture, see the error above.', 'error')
    except KeyboardInterrupt:
        log('Stopping capture...', 'info')
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        session_.stop()
        log('Capture stopped successfully', 'info')

    log(f'Capture saved at: {capture_system_.fs.get_root()}', 'info')
    log(f'Process it with: PYTHONPATH=src python -m capture.submit --capture-path "{capture_system_.fs.get_root()}"' + (' --calibrate hslu' if session_.is_calibration else ''), 'info')
    exit(0)
