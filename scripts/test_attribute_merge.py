"""Run only isolated tests, with external networking and real data roots disabled."""
import os
import socket
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ISOLATED = Path(tempfile.mkdtemp(prefix='seeq-attribute-tests-'))
ISOLATED.mkdir(parents=True, exist_ok=True)
os.environ['SEARCH_DATA_ROOT'] = str(ISOLATED / 'runtime')
os.environ['QDRANT_PATH'] = ':memory:'
os.environ['QDRANT_URL'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['ULTRALYTICS_OFFLINE'] = 'true'
os.environ['YOLO_AUTOINSTALL'] = 'false'
os.environ['YOLO_CONFIG_DIR'] = str(ISOLATED / 'yolo')
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'


def block_external_connect(self, address):
    # Windows implements socketpair using loopback TCP for asyncio's internal
    # wakeup pipe. Allow that exact stdlib caller, not arbitrary local endpoints.
    internal_socketpair = sys._getframe(1).f_code is socketpair_code
    if self.family in (socket.AF_INET, socket.AF_INET6) and not internal_socketpair:
        raise RuntimeError('External network disabled during attribute merge tests')
    return original_connect(self, address)


original_connect = socket.socket.connect
socketpair_code = getattr(socket, '_fallback_socketpair', lambda: None).__code__
socket.socket.connect = block_external_connect

import pytest  # noqa: E402 -- configure isolated roots/network before loading pytest

raise SystemExit(pytest.main(['-q', '-p', 'no:cacheprovider', '--basetemp', str(ISOLATED / 'pytest'), *sys.argv[1:]]))
