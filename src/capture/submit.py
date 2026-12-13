import sys
from pathlib import Path
from typing import Optional

import click

src_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(src_root))

from capture.session import SyncedSession
from tasks.calibration import load_session_board


def _parse_camera_indices(ctx, param, value):
    if value is None:
        return None
    try:
        indices = [int(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise click.BadParameter("use comma-separated camera indices, for example 4,5,7,8,9") from exc
    if not indices or any(index < 0 for index in indices):
        raise click.BadParameter("camera indices must be non-negative")
    if len(indices) != len(set(indices)):
        raise click.BadParameter("camera indices must be unique")
    return indices


@click.command()
@click.option("--capture-path", type=click.Path(exists=True, file_okay=False, path_type=Path), help="Local capture folder (out/Captures/<capture>). Skips the NAS and the capture workbook.")
@click.option("--session-name", help="Session name from the capture workbook. With --capture-path it only names the session in the cache (default: the capture folder name).")
@click.option("--calibrate", "calibration_method", type=click.Choice(["hslu", "caliscope"], case_sensitive=False), help="Treat the session as a calibration capture and calibrate it with this method.")
@click.option("--board-square-size-cm", type=click.FloatRange(min=0, min_open=True), help="Square size measured on the printed calibration board, in cm. Needed when the capture did not record it, or to correct it.")
@click.option("--calibration-session-name", help="Calibrated session to reconstruct with. Without it, processing stops after preprocessing.")
@click.option("--cam-idx", callback=_parse_camera_indices, help="Comma-separated camera indices to reconstruct with, e.g. 4,5,7,8,9.")
@click.option("--start-frame", type=click.IntRange(min=0), default=0, show_default=True)
@click.option("--total-frames", type=int, default=-1, show_default=True, help="-1 processes all remaining frames.")
@click.option("--orbit-type", type=click.Choice(["audience", "interpolated"]), default="interpolated", show_default=True)
@click.option("--save-ply", is_flag=True, help="Also write each camera's cleaned point cloud per frame, in world coordinates, to reconstruction/<type>/camNN/<frame>.ply.")
@click.option("--excel-sheet", default="Apr_May 2025", show_default=True)
@click.option("--excel-file", type=click.Path(path_type=Path), default=Path("Capture Sessions.xls"), show_default=True)
@click.option("--force", is_flag=True, help="Re-stage inputs and force synchronization/reconstruction outputs.")
@click.option("--interactive-annotation", is_flag=True, help="Pause for interactive segmentation annotation.")
@click.option("--export-graph", is_flag=True, help="Write an SVG of the submitted task graph.")
@click.option("--wait", is_flag=True, help="Wait for the submitted pipeline and report its final result.")
def submit_pipeline(
    capture_path: Optional[Path],
    session_name: Optional[str],
    calibration_method: Optional[str],
    board_square_size_cm: Optional[float],
    calibration_session_name: Optional[str],
    cam_idx: Optional[list[int]],
    start_frame: int,
    total_frames: int,
    orbit_type: str,
    save_ply: bool,
    excel_sheet: str,
    excel_file: Path,
    force: bool,
    interactive_annotation: bool,
    export_graph: bool,
    wait: bool,
):
    """
    Queue the processing of one capture: staging, synchronization, then calibration (calibration captures) or
    preprocessing and, when a calibration session is given, PCD/Gaussian-splat reconstruction.
    """
    if capture_path is None and session_name is None:
        raise click.UsageError("give either --capture-path or --session-name")
    if calibration_method is not None and calibration_session_name is not None:
        raise click.UsageError("--calibrate and --calibration-session-name are exclusive: a capture is either a calibration or a performance")
    if calibration_session_name is not None and cam_idx is None:
        raise click.BadParameter("required for reconstruction", param_hint="--cam-idx")
    if total_frames == 0 or total_frames < -1:
        raise click.BadParameter("must be -1 or a positive integer", param_hint="--total-frames")

    if calibration_method is not None and capture_path is not None:
        try:
            load_session_board(capture_path / 'session_metadata.json', board_square_size_cm)
        except ValueError as e:
            raise click.UsageError(str(e))

    if capture_path is not None:
        session = SyncedSession.from_capture(capture_path, session_name=session_name)
    else:
        session = SyncedSession(session_name=session_name, excel_sheet=excel_sheet, excel_file_path=excel_file)

    session.download_from_nas(force=force).synchronize(force=force)
    if calibration_method is not None:
        session.calibrate(calibration_method=calibration_method, board_square_size_cm=board_square_size_cm)
    else:
        session.preprocess(interactive_annotation=interactive_annotation)
        if calibration_session_name is not None:
            session.reconstruct(
                calibration_session_name=calibration_session_name,
                start_frame=start_frame,
                total_frames=total_frames,
                cam_idx=cam_idx,
                orbit_type=orbit_type,
                force=force,
                save_ply=save_ply,
            )

    result = session.to_celery(export_graph=export_graph, export_format="svg").submit()
    click.echo(f"Submitted pipeline {result.id} for {session.session_name} (cache: {session.capturestudio_cache_path}).")
    if wait:
        result.get()
        click.echo(f"Pipeline {result.id} completed successfully.")


if __name__ == "__main__":
    submit_pipeline()
