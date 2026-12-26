"""The frozen scripted session: every number the harness returns must stay what it was (scripts/mcp_regression.py)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("mcp_regression", ROOT / "scripts" / "mcp_regression.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load()


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    return R.run(tmp_path_factory.mktemp("regression_full"), profile="full")


def test_the_scripted_session_returns_the_frozen_numbers(full):
    want = json.loads(R.SNAPSHOT.read_text())
    got = R.leaves(full)
    assert len(want) > 1500
    bad = R.differences(got, want, tol=1e-9)
    assert not bad, f"{len(bad)} numbers moved against tests/snapshots/mcp_regression.json:\n" + "\n".join(bad[:30])


DIGESTS = ("journal",)          # steps whose lean form is a different document (a digest), not the same result reshaped


def test_in_the_lean_profile_every_number_is_the_full_number_at_four_figures(full, tmp_path):
    from edgekit.mcp import lean
    from edgekit.mcp.tools import as_text
    small = R.run(tmp_path, profile="lean")
    want = R.leaves(full)
    got = R.leaves({k: lean.expand(v) for k, v in small.items() if k not in DIGESTS})
    bad = [f"{k}: lean {v}, full {want.get(k)}" for k, v in got.items() if k not in want or v not in (lean.sig4(want[k]), want[k])]
    assert not bad, f"{len(bad)} lean numbers are not the full number rounded to 4 significant figures:\n" + "\n".join(bad[:30])
    assert len(got) > 0.93 * len(want)                          # and almost all of them are still there (defaults and digests aside)
    assert sum(len(as_text(v)) for v in small.values()) < 0.8 * sum(len(as_text(v)) for v in full.values())
