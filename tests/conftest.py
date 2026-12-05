"""Make the project root importable and share a cached dataset fixture."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def prepared():
    from src.data import prepare

    return prepare()
