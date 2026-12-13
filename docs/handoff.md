# Capturing and processing with your own Orbbec cameras

This guide takes you from a fresh checkout to preprocessed (and optionally reconstructed) captures, all on one
machine. You do not need the HSLU NAS or the capture workbook.

You will:

1. set up the machine once,
2. capture a calibration session and a performance,
3. process both on your own Celery workers.

## 1. One-time setup

**Requirements**: Linux, Python 3.12, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU for segmentation and
Gaussian splats with the CUDA 12.8 toolkit (PyTorch is built for it), Docker (for the message broker), and Orbbec Femto Bolt cameras wired for hardware sync.

1. Get the code and install it:

   ```bash
   git clone --recurse-submodules git@github.com:irc-hslu/capturestudio.git && cd capturestudio
   CUDA_HOME=/usr/local/cuda-12.8 uv sync
   cp .env.example .env
   ```

2. In `.env`, set these paths (leave the `NAS*` variables as they are; local captures don't use them):

   | Variable              | What it is                                                                      |
   |-----------------------|---------------------------------------------------------------------------------|
   | `CAPTURESTUDIO_CACHE` | Where processed frames are written. A fast local disk with plenty of space.     |
   | `RESULTS_ROOT`        | Where reconstructions and videos end up (defaults to `out/`).                   |
   | `TORCH_HOME`          | Where the model checkpoints live. Set it to the `torch_home` folder in the repo. |

   Put the `checkpoints.zip` we send you in the repo root and unzip it:

   ```bash
   unzip -q checkpoints.zip -d torch_home
   ```

   This gives `torch_home/checkpoints/` with `sam/sam3.pt` (segmentation), `videoflow/BOF_sintel.pth` (optical flow)
   and `gpsgaussian/gps-154-best.pth`, `gpsgaussian/gps-85-best.pth` (Gaussian splats).

3. Plug in all cameras and write the camera config. This lists the connected cameras and creates
   `config/orbbec/c<N>.json`, where `N` is the number of cameras:

   ```bash
   PYTHONPATH=src uv run python src/capture/setup.py --primary-camera 1
   ```

   Then open the file and check two things:

   - **`primary`** is the physical index of the camera whose *sync out* cable feeds the other cameras' *sync in*.
     Follow the cable; getting this wrong is the most common reason a camera records nothing.
   - **`physical_index`** follows the cameras' order around the stage (1, 2, 3, ... going around). Neighbouring
     indices are treated as neighbouring cameras during reconstruction, so this order matters.

   Run the command again after replacing a camera; cameras that are already listed keep their index.

## 2. Capture

Every capture starts with the same interactive command:

```bash
PYTHONPATH=src uv run python src/capture/session.py
```

Answer the prompts. The defaults are good unless stated below:

| Prompt                          | Answer                                                                        |
|---------------------------------|-------------------------------------------------------------------------------|
| Total number of cameras         | Number of connected cameras (must match your `c<N>.json`).                    |
| Number of depth cameras         | `all` (default). `hslu` calibration needs depth on every camera.              |
| Primary camera                  | `config` (default): the primary from your `c<N>.json`.                        |
| Is this a calibration run?      | `Yes` for the calibration session, `No` for performances.                     |
| Printed board pattern           | `charuco_6x4_a2` (calibration runs only).                                     |
| Measured square size ... in cm  | One square on your print, measured with a ruler, e.g. `9.5` (calibration only). |
| Store batches using HDF5?       | `Yes`.                                                                        |

A monitor window opens on the rightmost screen and shows all cameras side by side, ordered by physical index, with
depth in the bottom-right corner of each tile. Each tile is labelled with its camera's live frame rate. If a camera
delivers nothing, its tile gets a red frame and the preview dims and names it; that is almost always a sync cable or
the wrong primary camera. `q` only closes the monitor. Press `Ctrl+C` in the terminal to stop recording. Wait until the
terminal prints `Capture saved at: ...` before unplugging anything.

While recording, the frames are already unpacked into `$CAPTURESTUDIO_CACHE` in the background ("live staging"). It
runs at the lowest priority and pauses whenever the cameras need the machine, so it never costs frames, and processing
can start the moment you stop. It needs about as much free space in `$CAPTURESTUDIO_CACHE` as the capture itself;
pass `--no-live-staging` to `session.py` to turn it off.

Each capture is a folder in `out/Captures/`. Before moving on, check that it contains one folder per camera, a
`session_metadata.json`, and a `monitor.mp4` that looks right.

**Calibration session**: record one before the performances and again whenever a camera moves. Print
`resources/calibration_patterns/charuco_6x4_a2/charuco.png` as large as you can (A2 gives about 9.5 cm squares), mount it
flat and rigid, and measure one square on the print. The capture asks for that size: it sets the scale of the whole
calibration, so measure it carefully. Slowly walk it through the whole capture volume so that every camera
sees it, together with its neighbours, from several distances and angles. One to two minutes is enough. During a
calibration capture the monitor marks the board corners it finds on every tile and shows `view covered: N%`, the
share of that camera's view the board has passed through so far. Keep going until every camera has seen the board
often and over a good part of its view.

## 3. Process

### Start the workers (once per boot)

Start the broker and result store:

```bash
docker run -d --name rabbitmq -p 5672:5672 rabbitmq:3
docker run -d --name redis -p 6379:6379 redis:7
```

Then, from `src/`, start one CPU worker and two GPU workers per GPU (`gpu` and `gpu_light`), each in its own terminal (or tmux window):

```bash
cd src
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run celery -A tasks worker -Q cpu --concurrency="$(nproc)" --hostname=cpu@%h --loglevel=INFO
```

```bash
cd src
CUDA_VISIBLE_DEVICES=0 uv run celery -A tasks worker -Q gpu --concurrency=1 --hostname=gpu0@%h --loglevel=INFO
```

```bash
cd src
CUDA_VISIBLE_DEVICES=0 uv run celery -A tasks worker -Q gpu_light --concurrency=2 --hostname=gpu0light@%h --loglevel=INFO
```

The `gpu` worker runs segmentation one task at a time (it needs about 11 GB and does not get faster in parallel). The
`gpu_light` worker runs depth alignment, depth filtering and optical flow two at a time, which is 1.5x faster; both
together peak at about 12 GB. For a second GPU, start the same two workers with `CUDA_VISIBLE_DEVICES=1` and
hostnames `gpu1@%h` and `gpu1light@%h`. If the machine runs out of memory, lower the CPU worker's `--concurrency`.

Optionally, watch progress in Flower at <http://localhost:5555>:

```bash
cd src && uv run celery -A tasks flower --port=5555
```

### Submit the captures

All commands are run from the repository root. `--session-name` is the name the capture gets in
`CAPTURESTUDIO_CACHE`; pick something readable.

1. Calibration session:

   ```bash
   PYTHONPATH=src uv run python -m capture.submit \
     --capture-path "out/Captures/<calibration capture folder>" \
     --session-name Calib_1 \
     --calibrate hslu --wait
   ```

   Add `--board-square-size-cm <size>` if the capture did not record the size, or recorded a wrong one. Either method
   works and keeps the cameras' factory intrinsics, solving only the camera poses: `hslu` lifts the board corners to 3D
   with depth, so it needs depth on every camera; `caliscope` runs Caliscope's bundle adjustment on the 2D corners only,
   so it does not. Reconstruction uses whichever calibration of the session was written last.

2. Performance, preprocessing only (segmentation masks, optical flow, depth alignment and filtering):

   ```bash
   PYTHONPATH=src uv run python -m capture.submit \
     --capture-path "out/Captures/<performance capture folder>" \
     --session-name Performer_1_Perf_1
   ```

3. Performance, preprocessing and reconstruction with the calibration from step 1:

   ```bash
   PYTHONPATH=src uv run python -m capture.submit \
     --capture-path "out/Captures/<performance capture folder>" \
     --session-name Performer_1_Perf_1 \
     --calibration-session-name Calib_1 \
     --cam-idx 1,2,3,4,5
   ```

   `--cam-idx` lists the physical indices of the cameras to reconstruct with. Use `--start-frame` and
   `--total-frames` to reconstruct only part of the performance. Add `--save-ply` to also get each camera's cleaned
   point cloud per frame, in world coordinates (metres), at `reconstruction/pcd_bilateral_temporal/cam<NN>/<frame>.ply`;
   on an already processed session it only adds the files. Recalibrate whenever a camera is moved or bumped: the
   calibration must be recorded with the rig exactly as it is for the performance.

`submit` returns as soon as the job is queued (add `--wait` to block until it finishes). Each session's outputs are linked at `out/ProcessedCaptures/<session name>`. Frames staged during the
capture are picked up under the session name you give, so unpacking is skipped. Resubmitting the same capture is safe:
frames that were already processed are skipped. Use `--force` to redo everything from scratch.

Processed frames are written to `$CAPTURESTUDIO_CACHE/Captures_Local/<session name>/orbbec/cam<NN>/`. Each camera
folder has `color/`, `depth/`, `mask/`, `depth_aligned/`, `depth_filtering_bilateral_temporal/` and
`parameters/` subfolders.

## Troubleshooting

| Symptom                                                   | Fix                                                                                                    |
|-----------------------------------------------------------|--------------------------------------------------------------------------------------------------------|
| `Too many devices connected`                              | More cameras are plugged in than the config lists. Rerun step 1.3.                                     |
| `Only k of N configured cameras are connected`            | A camera is missing. Check its USB and sync cables before recording.                                   |
| Monitor stays black, a camera tile shows 0 fps in red, or a camera folder has no `.h5` files | The primary is not the camera driving the sync cable. Set `primary` in `c<N>.json` to the camera the cable starts from (or pass `--primary-camera`), then rerun. If a camera still shows 0 fps, reboot the cameras. |
| `Request failed, device response with unknown error!`     | A camera is stuck after a crashed capture. Run `PYTHONPATH=src uv run python src/capture/setup.py --reboot`. |
| `Buffer overflow - dropping frame` in the capture log     | The disk can't keep up. Record to a faster disk, or lower the depth resolution.                        |
| `Timestamp-based synchronization failed`                  | The cameras were not hardware-synced during capture. Check the sync cabling and recapture.             |
| `undefined symbol` in `torch_generic_nms`, `cc_torch` or `diff_gauss` | A CUDA extension was built against another torch. Run `CUDA_HOME=/usr/local/cuda-12.8 uv sync --reinstall-package torch-generic-nms --reinstall-package cc-torch --reinstall-package diff-gauss` and restart the workers. |
| The reconstruction jumps when the view switches between cameras, or `submit` warns `camNN moved by … px since calibration` | A camera moved after the calibration was recorded (even a light bump of a mount is enough). Record a new calibration and resubmit with it. |
| A task failed                                             | Look up its traceback in Flower or in the worker's terminal, fix the cause, and resubmit the capture. |
| Calibration or reconstruction looks off (scale, misaligned cameras, warped edges) | Check lens distortion first. Orbbec says frames arrive undistorted, but our tests on real calibrations disagree: the factory color distortion (`parameters/color_dist.npy`) improves calibration accuracy, and the depth distortion (`depth_dist.npy`, applied in `src/preprocessing/depth/d2c.py`) keeps edge boards at ~1 % size error instead of ~4 %. If your firmware really undistorts, rerun a calibration with each set to zero and compare reprojection RMSE and board size error. |
