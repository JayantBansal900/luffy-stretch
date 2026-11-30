import contextlib
import os
import sys


@contextlib.contextmanager
def quiet_native_stderr():
    """Silence C++ log output (MediaPipe / TFLite) written straight to the
    stderr file descriptor. Python exceptions still propagate normally."""
    sys.stderr.flush()
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)
