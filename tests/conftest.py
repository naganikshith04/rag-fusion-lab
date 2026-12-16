from pathlib import Path

import pytest

from ragfusion.config import Settings
from ragfusion.data import load_fixture
from ragfusion.fakes import FakeEmbedder, ScriptedExpander
from ragfusion.stack import build_stack

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def root():
    return ROOT


@pytest.fixture
def fixture_data():
    return load_fixture(ROOT / "fixtures")


@pytest.fixture
def stack(fixture_data):
    docs, _ = fixture_data
    return build_stack(docs, FakeEmbedder(), ScriptedExpander(), Settings())
