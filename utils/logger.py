import logging
import sys
import os
from datetime import datetime, timezone

def setup_logger(debug: bool = False, log_dir: str = None, tag: str = None):
    """
    Configure the shared logger with console output and, optionally,
    an additional timestamped log file.

    Args:
        debug:   If True, sets DEBUG level (else INFO).
        log_dir: If given, also writes logs to a timestamped file in
                 this directory.
        tag:     Optional suffix for the log filename (e.g. 'roi500').
    """
    logger = logging.getLogger('shared_logger')

    if debug:
        logger.setLevel(logging.DEBUG)
    else:
        logger.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    if not logger.handlers:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.DEBUG)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # File handler: nur hinzufügen wenn noch keiner existiert (verhindert
    # doppelte Dateien bei mehrfachem setup_logger()-Aufruf im selben Run)
    has_file_handler = any(isinstance(h, logging.FileHandler) for h in logger.handlers)
    if log_dir and not has_file_handler:
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        suffix = f'_{tag}' if tag else ''
        log_path = os.path.join(log_dir, f'run_{ts}{suffix}.log')

        file_handler = logging.FileHandler(log_path, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.info(f"Logging to file: {log_path}")

    return logger