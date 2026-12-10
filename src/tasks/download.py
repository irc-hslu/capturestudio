import json
import os
from pathlib import Path
from typing import Literal, Optional, Union

import h5py
import numpy as np

from tasks import app, AutoRetryTask
from utils.misc import log, PathUtils


def sendfile_copy(src: Path, dst: Path):
    """
    Copy ``src`` to ``dst`` in the kernel, so a crash never leaves a half-written ``dst`` behind.

    Parameters
    ----------
    src : Path
        File to copy.
    dst : Path
        Destination file. It only appears once the copy is complete.
    """
    dst = Path(dst)
    tmp = PathUtils.tmp_path(dst)
    with open(src, 'rb') as fsrc, open(tmp, 'wb') as fdst:
        offset = 0
        size = Path(src).stat().st_size
        while offset < size:
            offset += os.sendfile(fdst.fileno(), fsrc.fileno(), offset, size - offset)
    os.replace(tmp, dst)


def _session_dir(root: Union[str, Path], orbbec_id: str) -> Path:
    """
    Folder of a capture under ``root``. NAS roots keep captures in ``Orbbec_Fempto_Bolt/``, while a local capture
    folder (``out/Captures/<orbbec_id>``) sits directly under its root.

    Parameters
    ----------
    root : Union[str, Path]
        NAS (cache) root, or the parent of a local capture folder.
    orbbec_id : str
        Capture folder name, e.g. "l12_d6_s2x2_c12_synced_225_@01_05_2025_16_38_02".

    Returns
    -------
    Path
    """
    root = Path(root)
    return root / orbbec_id if (root / orbbec_id).is_dir() else root / 'Orbbec_Fempto_Bolt' / orbbec_id


def staged_marker(capturestudio_cache_root: Union[str, Path], cam_name: str) -> Path:
    """
    Marker file written once a camera has been fully staged in the CaptureStudio cache.

    Parameters
    ----------
    capturestudio_cache_root : Union[str, Path]
        Session root in the CaptureStudio cache, e.g. /mnt/fdata/CAPTURESTUDIO_CACHE/Thanos_2_Perf_1.
    cam_name : str
        Full camera name, e.g. "001 (CL8K14100HK)".

    Returns
    -------
    Path
    """
    return Path(capturestudio_cache_root) / 'orbbec' / f'cam{int(cam_name.split(" ", 1)[0]):02d}' / '.staged'


def _extract_orbbec_parameters_for_cam(captures_path_cam: Union[str, Path], cam_data: dict) -> None:
    """
    Extract camera parameters from JSON and store as numpy arrays.

    Parameters
    ----------
    captures_path_cam : Union[str, Path]
        Camera path where parameter folder will be created.
    cam_data : dict
        JSON data containing camera profile parameters.

    Returns
    -------
    None

    """
    captures_path_cam = Path(captures_path_cam)
    param_dir = captures_path_cam / 'parameters'
    param_dir.mkdir(parents=True, exist_ok=True)

    # Color intrinsics (3x3)
    if not (param_dir / 'color_intri.npy').exists():
        c_intri = np.array([
            [cam_data['color']['intrinsic']['fx'], 0, cam_data['color']['intrinsic']['cx']],
            [0, cam_data['color']['intrinsic']['fy'], cam_data['color']['intrinsic']['cy']],
            [0, 0, 1]
        ], dtype=np.float32)
        np.save(str(param_dir / 'color_intri.npy'), c_intri)

    # Color distortion (8,)
    if not (param_dir / 'color_dist.npy').exists():
        c_dist = np.array([
            cam_data['color']['distortion']['k1'],
            cam_data['color']['distortion']['k2'],
            cam_data['color']['distortion']['p1'],
            cam_data['color']['distortion']['p2'],
            cam_data['color']['distortion']['k3'],
            cam_data['color']['distortion'].get('k4', 0),
            cam_data['color']['distortion'].get('k5', 0),
            cam_data['color']['distortion'].get('k6', 0)
        ], dtype=np.float32)
        np.save(str(param_dir / 'color_dist.npy'), c_dist)

    if 'depth' in cam_data:
        # Depth intrinsics (3x3)
        if not (param_dir / 'depth_intri.npy').exists():
            d_intri = np.array([
                [cam_data['depth']['intrinsic']['fx'], 0, cam_data['depth']['intrinsic']['cx']],
                [0, cam_data['depth']['intrinsic']['fy'], cam_data['depth']['intrinsic']['cy']],
                [0, 0, 1]
            ], dtype=np.float32)
            np.save(str(param_dir / 'depth_intri.npy'), d_intri)

        # Depth distortion (8,)
        if not (param_dir / 'depth_dist.npy').exists():
            d_dist = np.array([
                cam_data['depth']['distortion']['k1'],
                cam_data['depth']['distortion']['k2'],
                cam_data['depth']['distortion']['p1'],
                cam_data['depth']['distortion']['p2'],
                cam_data['depth']['distortion']['k3'],
                cam_data['depth']['distortion'].get('k4', 0),
                cam_data['depth']['distortion'].get('k5', 0),
                cam_data['depth']['distortion'].get('k6', 0)
            ], dtype=np.float32)
            np.save(str(param_dir / 'depth_dist.npy'), d_dist)

        # Depth to color extrinsic (4x4 homogeneous)
        if not (param_dir / 'depth_extri2color.npy').exists():
            extri2color = cam_data['depth'].get('extrinsic_to_color', {
                "rot": [
                    [
                        0.9944801926612854,
                        0.0014649699442088604,
                        0.0010425772052258253
                    ],
                    [
                        -0.0015662702498957515,
                        0.9944796562194824,
                        0.10491778701543808
                    ],
                    [
                        -0.0008831204031594098,
                        -0.10491925477981567,
                        0.994480311870575
                    ]
                ],
                "trans": [
                    -32.3697509765625,
                    -1.0761730670928955,
                    1.671700358390808
                ]
            })
            rot = np.array(extri2color['rot'], dtype=np.float32)
            trans = np.array(extri2color['trans'], dtype=np.float32)
            extri = np.eye(4, dtype=np.float32)
            extri[:3, :3] = rot
            extri[:3, 3] = trans
            np.save(str(param_dir / 'depth_extri2color.npy'), extri)
    return True


def _from_nas_raw_to_capturestudio_cache_raw(nas_root: str, orbbec_id: str, cam_name: str, capturestudio_cache_root: str, force: bool = False):
    """
    Copy a camera's raw frames from the NAS (or a local capture folder) to the CaptureStudio cache.

    Parameters
    ----------
    nas_root : Union[str, Path]
        The root of the nas, before 'Orbbec_Fempto_Bolt', e.g. /media/charisoudis/nas_captures/Captures_Apr_May_2025.
    orbbec_id : str
        Orbbec recording ID, e.g. "l12_d6_s2x2_c12_synced_225_@01_05_2025_16_38_02".
    cam_name : str
        Full camera name as appearing on the NAS, e.g. "001 (CL8K14100HK)".
    capturestudio_cache_root : Union[str, Path]
        Destination root, up until and incl. the session name , e.g. /mnt/fdata/CAPTURESTUDIO_CACHE/Thanos_2_Perf_1.
    force : bool, optional
        Overwrite frames that are already in the cache.
    """
    nas_root = Path(nas_root)
    capturestudio_cache_root = Path(capturestudio_cache_root)

    # extract d2c parameters from session_metadata.json
    with open(_session_dir(nas_root, orbbec_id) / 'session_metadata.json', 'r') as f:
        json_data = json.load(f)['session_metadata']['cam_profiles']
    serial = cam_name.split(' ', 1)[1].strip('() ')
    _extract_orbbec_parameters_for_cam(Path(capturestudio_cache_root) / 'orbbec' / f'cam{int(cam_name.split(" ", 1)[0]):02d}', json_data[serial])

    for subfolder in ['raw_color', 'mask', 'flow_fwd', 'flow_bwd', 'raw_depth', 'depth_aligned', 'depth_filtering_bilateral_spatial', 'depth_filtering_bilateral_temporal']:
        nas_path = _session_dir(nas_root, orbbec_id) / subfolder / cam_name
        if not nas_path.exists():
            continue
        cache_path = capturestudio_cache_root / 'orbbec' / f'cam{int(cam_name.split(" ", 1)[0]):02d}' / subfolder.replace('raw_', '')
        cache_path.mkdir(parents=True, exist_ok=True)
        for item in nas_path.iterdir():
            if item.is_file() and (force or not (cache_path / item.name).exists()):
                sendfile_copy(item, cache_path / item.name)
    return True


def _from_nas_h5_to_nas_cache_h5(nas_root: str, orbbec_id: str, cam_name: str, nas_cache_root: str):
    """
    Downloads a camera folder from NAS to the NAS Cache path.

    Parameters
    ----------
    nas_root : Union[str, Path]
        The root of the nas, before 'Orbbec_Fempto_Bolt', e.g. /media/charisoudis/nas_captures/Captures_Apr_May_2025.
    orbbec_id : str
        Orbbec recording ID, e.g. "l12_d6_s2x2_c12_synced_225_@01_05_2025_16_38_02".
    cam_name : str
        Full camera name as appearing on the NAS, e.g. "001 (CL8K14100HK)".
    nas_cache_root : Union[str, Path]
        Destination root, before 'Orbbec_Fempto_Bolt' , e.g. /mnt/sdata/NAS_CACHE/.
    """
    nas_path = _session_dir(nas_root, orbbec_id) / cam_name
    nas_cache_path = _session_dir(nas_cache_root, orbbec_id) / cam_name
    if nas_cache_path.resolve() == nas_path.resolve():
        return True
    if not nas_cache_path.exists():
        nas_cache_path.mkdir(parents=True, exist_ok=True)
    h5_files_to_be_copied = []
    for item in nas_path.glob('*.h5'):
        if item.is_file():
            if (nas_cache_path / item.name).exists():
                # check file size
                if (nas_cache_path / item.name).stat().st_size != item.stat().st_size:
                    # delete the existing file and copy the new one
                    (nas_cache_path / item.name).unlink()
                else:
                    # file already exists and is the same size, skip copying
                    continue
            # add to copy list
            h5_files_to_be_copied.append((item, nas_cache_path / item.name))

    # Download session_metadata.json (only for first camera)
    if int(cam_name.split(' ', 1)[0]) == 1:
        nas_metadata_path = _session_dir(nas_root, orbbec_id) / 'session_metadata.json'
        nas_cache_metadata_path = _session_dir(nas_cache_root, orbbec_id) / 'session_metadata.json'
        if nas_metadata_path.exists() and not nas_cache_metadata_path.exists():
            h5_files_to_be_copied.append((nas_metadata_path, nas_cache_metadata_path))

    # start copying files and show progress
    for i, (src, dst) in enumerate(h5_files_to_be_copied):
        sendfile_copy(src, dst)
    return True


def stage_h5_batch(h5_path: Path, capturestudio_cache_path: Path, last_good_jpeg: Optional[np.ndarray] = None, force: bool = False) -> Optional[np.ndarray]:
    """
    Unpack one h5 batch of a camera into per-frame files of its CaptureStudio cache folder.

    Color frames are copied as the camera's original JPEG bytes after a cheap integrity check, and a corrupt frame is
    replaced by the previous good one so that color and depth stay index-aligned. Frames already in the cache are
    skipped, so the same batch can be staged live during capture and again afterwards at no cost.

    Parameters
    ----------
    h5_path : Path
        The closed h5 batch, e.g. .../001 (CL8K14100HK)/00001234-00005678.h5.
    capturestudio_cache_path : Path
        The camera's cache folder, e.g. /mnt/fdata/CAPTURESTUDIO_CACHE/Thanos_2_Perf_1/orbbec/cam01.
    last_good_jpeg : np.ndarray, optional
        The last good color frame of the previous batch, used if this batch starts with a corrupt frame.
    force : bool, optional
        Overwrite frames that are already in the cache.

    Returns
    -------
    np.ndarray or None
        The last good color frame, to pass on to the camera's next batch.
    """
    def needs_write(path: Path) -> bool:
        return force or not path.exists()

    def previous_staged_jpeg(color_path: Path) -> Optional[np.ndarray]:
        earlier = [f for f in color_path.parent.glob('*.jpg') if int(f.stem) < int(color_path.stem)]
        return np.fromfile(max(earlier, key=lambda f: int(f.stem)), dtype=np.uint8) if earlier else None

    (capturestudio_cache_path / 'color').mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, 'r') as hf:
        depth_keys = list(hf['depth'].keys()) if 'depth' in hf else []
        for i, color_ts in enumerate(hf['color'].keys()):
            color_path = capturestudio_cache_path / 'color' / f'{color_ts}.jpg'
            if needs_write(color_path):
                jpeg = hf['color'][color_ts][:]  # (N,) uint8
                if PathUtils.verify_jpeg_bytes(jpeg):
                    last_good_jpeg = jpeg
                else:
                    if last_good_jpeg is None:
                        last_good_jpeg = previous_staged_jpeg(color_path)
                    if last_good_jpeg is not None:
                        log(f'[stage_h5_batch] Corrupt color frame {color_ts} in {h5_path.name}. Duplicating previous frame.', 'warning')
                        jpeg = last_good_jpeg
                    else:
                        log(f'[stage_h5_batch] Corrupt color frame {color_ts} in {h5_path.name} and no previous frame to duplicate. Skipping it and its depth frame.', 'error')
                        continue
                PathUtils.write_file(color_path, jpeg.tobytes(), fsync=False)

            for modality, ext in (('mask', 'jpg'), ('flow_fwd', 'png'), ('flow_bwd', 'png')):
                modality_path = capturestudio_cache_path / modality / f'{color_ts}.{ext}'
                if modality in hf and color_ts in hf[modality] and needs_write(modality_path):
                    modality_path.parent.mkdir(exist_ok=True)
                    PathUtils.write_file(modality_path, hf[modality][color_ts][...].tobytes(), fsync=False)

            if i >= len(depth_keys):
                continue
            depth_ts = depth_keys[i]
            depth_path = capturestudio_cache_path / 'depth' / f'{depth_ts}.png'
            if needs_write(depth_path):
                depth_path.parent.mkdir(exist_ok=True)
                depth_data = hf['depth'][depth_ts]
                if depth_data.dtype == np.uint8 and depth_data.ndim == 1:
                    PathUtils.write_file(depth_path, depth_data[...].tobytes(), fsync=False)
                else:
                    PathUtils.write_file(depth_path, np.asarray(depth_data[:], dtype=np.uint16), png_type='depth', fsync=False)  # (H, W) uint16

            for modality in ('depth_aligned', 'depth_filtering_bilateral_spatial', 'depth_filtering_bilateral_temporal'):
                modality_path = capturestudio_cache_path / modality / f'{depth_ts}.png'
                if modality in hf and depth_ts in hf[modality] and needs_write(modality_path):
                    modality_path.parent.mkdir(exist_ok=True)
                    PathUtils.write_file(modality_path, hf[modality][depth_ts][...].tobytes(), fsync=False)
    return last_good_jpeg


def _from_nas_cache_h5_to_capturestudio_cache_raw(nas_cache_root: str, orbbec_id: str, cam_name: str, capturestudio_cache_root: str, force: bool = False):
    """
    Unpack a camera's h5 batches into per-frame files in the CaptureStudio cache.

    Color frames are copied as the camera's original JPEG bytes (no decode/re-encode), after a cheap integrity check.
    A corrupt frame is replaced by the previous good one so that color and depth stay index-aligned. Every file is
    written atomically and frames already in the cache are skipped, so an interrupted staging resumes where it stopped.

    Parameters
    ----------
    nas_cache_root : Union[str, Path]
        The root of the nas cache, before 'Orbbec_Fempto_Bolt', e.g. /mnt/sdata/NAS_CACHE/Captures_Apr_May_2025, or the
        parent of a local capture folder.
    orbbec_id : str
        Orbbec recording ID, e.g. "l12_d6_s2x2_c12_synced_225_@01_05_2025_16_38_02".
    cam_name : str
        Full camera name as appearing on the NAS and the NAS_CACHE, e.g. "001 (CL8K14100HK)".
    capturestudio_cache_root : Union[str, Path]
        Destination root, up until and incl. the session name , e.g. /mnt/fdata/CAPTURESTUDIO_CACHE/Thanos_2_Perf_1.
    force : bool, optional
        Overwrite frames that are already in the cache.
    """
    session_path = _session_dir(nas_cache_root, orbbec_id)
    capturestudio_cache_path = Path(capturestudio_cache_root) / 'orbbec' / f'cam{int(cam_name.split(" ", 1)[0]):02d}'
    capturestudio_cache_path.mkdir(parents=True, exist_ok=True)

    with open(session_path / 'session_metadata.json', 'r') as f:
        json_data = json.load(f)['session_metadata']['cam_profiles']
    serial = cam_name.split(' ', 1)[1].strip('() ')
    _extract_orbbec_parameters_for_cam(capturestudio_cache_path, json_data[serial])
    if not (capturestudio_cache_path.parent / 'session_metadata.json').exists():
        sendfile_copy(session_path / 'session_metadata.json', capturestudio_cache_path.parent / 'session_metadata.json')

    last_good_jpeg = None
    for h5_path in sorted((session_path / cam_name).glob('*.h5'), key=lambda x: int(x.stem.split('-')[0])):
        last_good_jpeg = stage_h5_batch(h5_path, capturestudio_cache_path, last_good_jpeg=last_good_jpeg, force=force)
    return True


def _detect_nas_format(nas_root: str, orbbec_id: str) -> Literal['raw', 'h5']:
    """
    Detect the format of the Orbbec recording on the NAS.

    Parameters
    ----------
    nas_root : Union[str, Path]
        The root of the nas, before 'Orbbec_Fempto_Bolt', e.g. /media/charisoudis/nas_captures/Captures_Apr_May_2025.
    orbbec_id : str
        Orbbec recording ID, e.g. "l12_d6_s2x2_c12_synced_225_@01_05_2025_16_38_02".

    Returns
    -------
    str
        'raw' if the recording is in raw format, 'h5' if it is in h5 format.
    """
    nas_path = _session_dir(nas_root, orbbec_id)
    if (nas_path / 'raw_color').exists():
        return 'raw'

    # find the first camer folder (i.e. a folder that starts with numbers3 digits, followed by a space and a camera SN in parentheses)
    first_camera_folder = next((d for d in nas_path.iterdir() if d.is_dir() and d.name[0:3].isdigit() and ' (' in d.name), None)
    if first_camera_folder is None:
        raise ValueError(f"Could not find any camera folder in {nas_path}. Expected a folder starting with 3 digits followed by a space and a camera SN in parentheses.")
    return 'h5'


@app.task(name="download.download_from_nas", base=AutoRetryTask)
def download_from_nas(nas_root: str, orbbec_id: str, cam_name: str, capturestudio_cache_root: str, nas_cache_root: str = None, force: bool = False):
    """
    Run the download task based on the provided parameters.

    Parameters
    ----------
    nas_root : Union[str, Path]
        The root of the nas, before 'Orbbec_Fempto_Bolt', e.g. /media/charisoudis/nas_captures/Captures_Apr_May_2025.
    orbbec_id : str
        Orbbec recording ID, e.g. "l12_d6_s2x2_c12_synced_225_@01_05_2025_16_38_02".
    cam_name : str
        Full camera name as appearing on the NAS, e.g. "001 (CL8K14100HK)".
    capturestudio_cache_root : Union[str, Path]
        Destination root, up until and incl. the session name , e.g. /mnt/fdata/CAPTURESTUDIO_CACHE/Thanos_2_Perf_1 or /root/CAPTURESTUDIO_CACHE/Thanos_2_Perf_1.
    nas_cache_root : Union[str, Path], optional
        The root of the nas cache, before 'Orbbec_Fempto_Bolt', e.g. /mnt/sdata/NAS_CACHE/Captures_Apr_May_2025 or /root/NAS_CACHE/Captures_Apr_May_2025.
        If not provided, it will be set to the same value as `capturestudio_cache_root`.
    force : bool, optional
        Re-stage every frame, even those already in the CaptureStudio cache.
    """
    marker = staged_marker(capturestudio_cache_root, cam_name)
    marker.unlink(missing_ok=True)
    if _detect_nas_format(nas_root, orbbec_id) == 'raw':
        _from_nas_raw_to_capturestudio_cache_raw(nas_root, orbbec_id, cam_name, capturestudio_cache_root, force=force)
    else:
        _from_nas_h5_to_nas_cache_h5(nas_root, orbbec_id, cam_name, nas_cache_root)
        _from_nas_cache_h5_to_capturestudio_cache_raw(nas_cache_root, orbbec_id, cam_name, capturestudio_cache_root, force=force)
    marker.touch()
    return None
