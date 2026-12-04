import logging
import os
from datetime import datetime
from pathlib import Path

# The environment variable that sets the level of the messages shown, and the level without it.
LEVEL_VARIABLE = "LOGLEVEL"
DEFAULT_LEVEL = "INFO"

MESSAGE_FORMAT = "| %(asctime)s | %(levelname)s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
# A log file is named after the moment its run starts.
LOG_NAME_FORMAT = "%Y-%m-%d_%H.%M.%S.log"


def setup_logger(log_dir: Path | None = None, level: str | None = None) -> None:
    """Set up the logging of a run: to the console, and to a file when a directory is given.

    Call it once, when your program starts. Every module then logs through its own
    `logging.getLogger(__name__)`.

    Args:
        log_dir: The directory to write the log file of this run into; it is created if it
            does not exist. None logs to the console only.
        level: The level of the messages shown, such as `DEBUG`. None takes it from the
            environment variable `LOGLEVEL`, and shows `INFO` and above without it.
    """
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_name = datetime.now().strftime(LOG_NAME_FORMAT)
        handlers.append(logging.FileHandler(log_dir / log_name, encoding="utf-8", delay=True))

    logging.basicConfig(
        level=(level or os.environ.get(LEVEL_VARIABLE, DEFAULT_LEVEL)).upper(),
        format=MESSAGE_FORMAT,
        datefmt=DATE_FORMAT,
        handlers=handlers,
        # A notebook or a test runner may have set logging up already: this replaces it.
        force=True,
    )
