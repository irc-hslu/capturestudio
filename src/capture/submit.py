import sys
from pathlib import Path

import click

src_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(src_root))

from capture.session import SyncedSession


def _parse_camera_indices(ctx, param, value):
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
@click.option("--session-name", required=True, help="Session name from the capture workbook.")
@click.option("--calibration-session-name", required=True, help="Previously calibrated session to use.")
@click.option("--start-frame", type=click.IntRange(min=0), default=0, show_default=True)
@click.option("--total-frames", type=int, default=-1, show_default=True, help="-1 processes all remaining frames.")
@click.option(
    "--cam-idx",
    required=True,
    callback=_parse_camera_indices,
    help="Comma-separated camera indices, e.g. 4,5,7,8,9.",
)
@click.option("--orbit-type", type=click.Choice(["audience", "interpolated"]), default="interpolated", show_default=True)
@click.option("--excel-sheet", default="Apr_May 2025", show_default=True)
@click.option("--excel-file", type=click.Path(path_type=Path), default=Path("Capture Sessions.xls"), show_default=True)
@click.option("--force", is_flag=True, help="Redownload inputs and force synchronization/reconstruction outputs.")
@click.option("--interactive-annotation", is_flag=True, help="Pause for interactive segmentation annotation.")
@click.option("--export-graph", is_flag=True, help="Write an SVG of the submitted task graph.")
@click.option("--wait", is_flag=True, help="Wait for the submitted pipeline and report its final result.")
def submit_pipeline(
    session_name: str,
    calibration_session_name: str,
    start_frame: int,
    total_frames: int,
    cam_idx: list[int],
    orbit_type: str,
    excel_sheet: str,
    excel_file: Path,
    force: bool,
    interactive_annotation: bool,
    export_graph: bool,
    wait: bool,
):
    """Queue preprocessing and PCD/Gaussian-splat reconstruction for one session."""
    if total_frames == 0 or total_frames < -1:
        raise click.BadParameter("--total-frames must be -1 or a positive integer", param_hint="--total-frames")

    session = SyncedSession(
        session_name=session_name,
        excel_sheet=excel_sheet,
        excel_file_path=excel_file,
    )
    session.download_from_nas(force=force)
    session.synchronize(force=force)
    session.preprocess(interactive_annotation=interactive_annotation)
    session.reconstruct(
        calibration_session_name=calibration_session_name,
        start_frame=start_frame,
        total_frames=total_frames,
        cam_idx=cam_idx,
        orbit_type=orbit_type,
        force=force,
    )
    result = session.to_celery(export_graph=export_graph, export_format="svg").submit()
    click.echo(f"Submitted pipeline {result.id} for {session_name}.")
    if wait:
        result.get()
        click.echo(f"Pipeline {result.id} completed successfully.")


if __name__ == "__main__":
    submit_pipeline()
