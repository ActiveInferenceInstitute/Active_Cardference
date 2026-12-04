"""Golden CLIs compare their shipped records by default and write only to approved paths."""

import argparse
import importlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from gnn_cards.validation import golden


@pytest.mark.parametrize("name", [
    "validation.baccarat_golden",
    "validation.blackjack_golden",
    "validation.kuhn_golden",
    "validation.leduc_golden",
    "validation.poker_frequencies_golden",
    "validation.war_golden",
    "core.rng_validation",
])
def test_golden_cli_no_output_checks_and_explicit_output_writes(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = importlib.import_module(f"gnn_cards.{name}")
    goldens = tmp_path / "site-packages/gnn_cards/validation/golden"
    goldens.mkdir(parents=True)
    bundled = goldens / module.GOLDEN_PATH.name
    original = module.GOLDEN_PATH.read_bytes()
    bundled.write_bytes(original)
    mtime = bundled.stat().st_mtime_ns
    record = json.loads(original)
    monkeypatch.setattr(golden, "GOLDEN_DIR", goldens)
    monkeypatch.setattr(module, "GOLDEN_PATH", bundled)
    monkeypatch.setattr(module, "build_record", lambda **_: record)

    assert module.main([]) == 0
    assert module.main(["--check"]) == 0
    with pytest.raises(SystemExit, match="2"):
        module.main(["--out", str(bundled)])
    alias = tmp_path / "alias.json"
    alias.symlink_to(bundled)
    with pytest.raises(SystemExit, match="2"):
        module.main(["--out", str(alias)])
    dest = tmp_path / "written.json"
    os.link(bundled, dest)
    assert module.main(["--out", str(dest)]) == 0
    assert not dest.samefile(bundled)
    assert json.loads(dest.read_bytes()) == record
    assert module.main(["--check", "--out", str(dest)]) == 0
    assert bundled.stat().st_mtime_ns == mtime
    assert bundled.read_bytes() == original


def test_explicit_output_can_update_the_owner_record_in_a_source_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def git(*argv: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *argv], check=True, capture_output=True)

    package = tmp_path / "src/gnn_cards"
    goldens = package / "validation/golden"
    goldens.mkdir(parents=True)
    (package / "__init__.py").touch()
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "gnn-cards"\n')
    target = goldens / "test.json"
    target.write_text('{}\n')
    git("init", "-q")
    git("add", ".")
    monkeypatch.setattr(golden, "GOLDEN_DIR", goldens)

    args = golden.parse_record_args(argparse.ArgumentParser(), ["--out", str(target)], target)
    assert not args.check
    golden.write_record(args.out, {"regenerated": True})
    assert json.loads(target.read_text()) == {"regenerated": True}
