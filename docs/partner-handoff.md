# CaptureStudio Partner Handoff

This runbook covers the supported capture, monitoring, batch-processing, and reconstruction-viewer entry points. Camera SDK/configuration files, calibration data, broker services, and paths under `.env` are workstation-specific and must be provided on the capture machine; do not commit credentials or local paths.

## Capture and live monitoring

1. Use Python 3.12 and install the repository environment with `uv sync`. The camera host also needs the compatible Orbbec SDK, camera configuration under `config/orbbec/`, calibration resources, and a working display for the OpenCV monitor.
2. Check local output and shared-memory capacity. Captures are written under `out/Captures/` by default. The default 64 frame slots × 8 MiB per camera reserve up to 512 MiB per camera (up to 6 GiB for 12 cameras), plus about 96 MiB for NAS upload queues. Lower `--buffer-slots` if `/dev/shm` or host memory is limited.
3. From the repository root, start the interactive capture entry point:

   ```bash
   PYTHONPATH=src python src/capture/session.py
   ```

   Choose camera count, depth-camera count, synchronization mode, storage format, and frame-buffer size at the prompts. The monitor window shows synchronized camera frames; `q` closes the monitor only. Use `Ctrl+C` in the capture terminal to stop recording and flush storage.

The monitor now processes each new synchronized cluster once, records at the configured color-camera frame rate, and overlays resized depth frames within each camera tile. Camera/storage workers, synchronization, and the NAS uploader block on shared events instead of busy-polling while idle; captured color/depth payloads are copied directly into shared memory without first concatenating a second frame-sized Python byte string. Storage batches flush at the configured batch size or after one second. Completed sync clusters are pruned from memory, and the sync and timestamp preview buffers wrap rather than stopping at their original 100,000-item capacity. A warning is logged if synchronization falls behind far enough to overwrite unread timestamps. Check the saved `monitor.mp4`, per-camera output, and `session_metadata.json` before handing off a capture.

## Start processing as soon as a session is available

The supported immediate-processing command submits preprocessing and both point-cloud and Gaussian-splat reconstruction branches to Celery; it replaces the old untracked `src/_misc/submission_scripts/*` examples. The session must already be present in the configured NAS path and the capture workbook, with `session_metadata.json` available. This entry point does **not** process an unuploaded local-only capture.

Start Redis and RabbitMQ using the host's service manager, then run workers from `src/` in separate terminals. `nproc` is a starting point for CPU task concurrency; reduce it if memory is the limiting resource. Keeping each worker to one OpenMP/MKL thread allows camera-level tasks to use the CPU pool without nested thread oversubscription. Keep GPU concurrency within available VRAM:

```bash
cd src
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 celery -A tasks worker --loglevel=INFO --concurrency="$(nproc)" -Q cpu --hostname=cpu@%h
```

```bash
cd src
CUDA_VISIBLE_DEVICES=0 celery -A tasks worker --loglevel=INFO --concurrency=1 -Q gpu --hostname=gpu0@%h
```

For multiple GPUs, start one GPU worker per device with a distinct `CUDA_VISIBLE_DEVICES` value and hostname. Confirm the task workers can load the configured model checkpoints before a partner session. Flower is optional for monitoring:

```bash
cd src
celery -A tasks flower --port=5555
```

Then submit from the repository root, replacing the example names and camera indices:

```bash
PYTHONPATH=src python -m capture.submit \
  --session-name "Performer_1_Performance_1" \
  --calibration-session-name "Calibration_Session" \
  --start-frame 0 \
  --total-frames -1 \
  --cam-idx 4,5,7,8,9
```

Use `PYTHONPATH=src python -m capture.submit --help` for all options. Submission is asynchronous by default: retain the printed task ID and inspect it in Flower at `http://localhost:5555`. Add `--wait` to block until the full pipeline completes, or `--export-graph` to save the task graph. `--force` redownloads inputs and forces synchronization/reconstruction outputs; it does not force every preprocessing task.

The pipeline downloads/stages each camera in parallel, synchronizes frames, preprocesses cameras in parallel, and then runs the PCD and Gaussian-splat reconstruction branches concurrently. PCD reconstruction is routed to the CPU queue and Gaussian-splat reconstruction to the GPU queue. Teaser generation and linking to the viewer follow the reconstruction branches. Avoid clearing shared broker/result databases to retry a job; submit the same session again and inspect failed task details first.

## Reconstruction viewer

The processing task links each completed session under `<RESULTS_ROOT>/reconstructions/<session>`. Run the viewer with `DATA_ROOT` set to `<RESULTS_ROOT>/reconstructions`:

```bash
cd recon-viewer
npm ci
DATA_ROOT=/path/to/results/reconstructions npm run dev
```

For production, build and start with the same `DATA_ROOT`. The landing page, session pages, and API routes are runtime-rendered against this root. Reconstruction files are streamed from the filesystem and support byte-range requests for seeking; keep the directory readable by the Node process.

## Readiness checks and known limits

- Verify all expected cameras are connected, their profiles are created, and disk/shared-memory capacity is sufficient before a partner session.
- A capture stop waits for storage consumers to drain and flush, with a 60-second timeout per consumer. Check the logs for timeout or buffer-overflow warnings.
- Reconstruction submission depends on local Redis/RabbitMQ, the Excel session record, NAS access, checkpoints, and correctly configured CPU/GPU workers.
- The current processing entry point requires NAS/workbook registration; a local-only reconstruction path is not yet implemented.
- The viewer build check is `cd recon-viewer && npm run build`.
