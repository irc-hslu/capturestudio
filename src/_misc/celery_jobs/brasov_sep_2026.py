from capture.session import SyncedSession
from utils.misc import log

if __name__ == '__main__':
    # Format: <session_name>|<calib_session_name>|<recon_t_start>|<recon_t_total>;...;...
    SYNC_SESSIONS_ = [
        'Brasov_3_Basist_and_Guitarist_calibration_0|-|0|15000',
        'Brasov_3_Basist_and_Guitarist_calibration_1|-|0|15000',
        'Brasov_3_Basist_and_Guitarist_calibration_2|-|0|15000',
        'Brasov_3_Basist_and_Guitarist_performance|Brasov_3_Basist_and_Guitarist_calibration_0|0|15000',
    ]

    submitted_job_ids = []
    for session_name_, calibration_session_name_, recon_start_frame_, recon_total_frames_ in [_.split('|') for _ in SYNC_SESSIONS_]:
        log(f'Processing Session: {session_name_} (calibration session: {calibration_session_name_})', 'info')
        job = SyncedSession(session_name_, excel_sheet='Brasov_September_2026')
        if calibration_session_name_ != '-':
            job = job.preprocess(interactive_annotation=False)
        else:
            job = job.calibrate(calibration_method=job.excel_data['Subject'])
        submitted_job_ids.append(
            job
                .to_celery(export_graph=False, export_format='pdf')
                .submit()
        )
