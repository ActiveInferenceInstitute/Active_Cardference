#!/usr/bin/env python3
"""Build a release candidate and exercise it in clean installed environments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tomllib
from contextlib import chdir
from html.parser import HTMLParser
from importlib import metadata
from pathlib import Path, PurePosixPath
from queue import Empty, Queue
from tempfile import TemporaryDirectory, mkdtemp
from threading import Thread
from typing import Any
from urllib.request import ProxyHandler, Request, build_opener
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
TWINE = "twine==7.0.0"
INSTALL_LINK_MODES = ("copy", "hardlink")
SDIST_FILES = {
    "AGENTS.md", "CITATION.cff", "CONTRIBUTING.md", "LICENSE", "README.md",
    "codemeta.json", "pyproject.toml", "uv.lock",
}
SDIST_DIRECTORIES = {"docs", "scripts", "specs", "src", "tests"}
TYPE_CHECK = """\
from typing import assert_type
from gnn_cards.aif import GNNPOMDPAgent, build_game_gnn_agent
from gnn_cards.games import LoadedGame, load_game

assert_type(load_game('kuhn'), LoadedGame)
assert_type(build_game_gnn_agent('kuhn', seat=0), GNNPOMDPAgent)
"""


def _run(command: list[str], cwd: Path, *, capture: bool = False) -> str:
    result = subprocess.run(command, cwd=cwd, check=True, text=True, capture_output=capture)
    return result.stdout.strip() if capture else ""


def _wheel_python(environment: Path) -> Path:
    return environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class _DashboardAssets(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.assets: dict[str, str] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "link" and attributes.get("rel") == "stylesheet":
            path, content_type = attributes.get("href"), "text/css"
        elif tag == "script" and "src" in attributes:
            path, content_type = attributes["src"], "text/javascript"
        else:
            return
        assert path and re.fullmatch(r"/[\w.-]+", path), path
        self.assets[path] = content_type


def _dashboard(model_ids: set[str]) -> dict[str, Any]:
    command = [sys.executable, "-B", "-I", "-m", "gnn_cards.dashboard", "--port", "0"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, encoding="utf-8") as server:
        output = server.stdout
        assert output is not None
        startup: Queue[str] = Queue()
        reader = Thread(target=lambda: startup.put(output.readline()), daemon=True)
        reader.start()
        try:
            try:
                line = startup.get(timeout=15)
            except Empty as exc:
                raise RuntimeError("Installed dashboard did not report its loopback URL") from exc
            match = re.fullmatch(r"Cardference table: (http://127\.0\.0\.1:[0-9]+)", line.strip())
            assert match is not None, f"Unexpected installed dashboard startup: {line!r}"
            url = match[1]
            opener = build_opener(ProxyHandler({}))
            with opener.open(f"{url}/", timeout=15) as response:
                assert response.headers.get_content_type() == "text/html"
                html = response.read().decode("utf-8")
                assert "Cardference" in html
            page = _DashboardAssets()
            page.feed(html)
            page.close()
            assert set(page.assets.values()) == {"text/css", "text/javascript"}
            for path, content_type in page.assets.items():
                with opener.open(f"{url}{path}", timeout=15) as response:
                    assert response.headers.get_content_type() == content_type, path
                    assert response.read().strip(), path
            with opener.open(f"{url}/api/catalog", timeout=15) as response:
                assert json.load(response)["games"]
            with opener.open(f"{url}/api/models", timeout=15) as response:
                assert {model["id"] for model in json.load(response)["models"]} == model_ids
            with opener.open(f"{url}/api/evidence", timeout=15) as response:
                assert json.load(response)["reports"]

            headers = {"Content-Type": "application/json", "Origin": url}
            start = Request(f"{url}/api/start", headers=headers,
                            data=b'{"game":"kuhn","strategy":"first-legal"}')
            with opener.open(start, timeout=15) as response:
                assert response.status == 201
                table = json.load(response)
            assert table["legal"]
            move = {"id": table["id"], "revision": table["revision"], "action": table["legal"][0]}
            act = Request(f"{url}/api/act", headers=headers, data=json.dumps(move).encode("utf-8"))
            with opener.open(act, timeout=15) as response:
                assert response.status == 200
                advanced = json.load(response)
            assert advanced["id"] == table["id"] and advanced["revision"] == table["revision"] + 1
            return {"assets": sorted(page.assets), "play_game": "kuhn", "moves": 1}
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
            reader.join(timeout=5)


def _play(backend: str, parser_identity: dict[str, str]) -> dict[str, int]:
    import numpy as np

    from gnn_cards.aif import NumPyRenderer, build_game_gnn_agent
    from gnn_cards.aif.render_pymdp import PymdpRenderer
    from gnn_cards.catalog import build_catalog
    from gnn_cards.core.rng import SeedTree
    from gnn_cards.engine import Orchestrator
    from gnn_cards.games import load_game

    decisions = {}
    options = {"backend": "pymdp"} if backend == "pymdp" else {}
    renderer_type = PymdpRenderer if backend == "pymdp" else NumPyRenderer
    for entry in build_catalog().games:
        if entry.name == "war" or (backend == "pymdp" and entry.name not in {"kuhn", "leduc"}):
            continue
        assert entry.playable and entry.players_min is not None and entry.players_max is not None
        for players in range(entry.players_min, entry.players_max + 1):
            game = load_game(entry.name, players=players)
            agents = [
                build_game_gnn_agent(entry.name, seat=seat, players=players, **options)
                for seat in range(players)
            ]
            engine = Orchestrator(game, agents, SeedTree(2026110814))
            episode = engine.play_episode(deal_id=0)
            engine.replay(episode)
            history = [decision for agent in agents for decision in agent.history]
            assert len(episode.payoffs) == players and history
            for agent in agents:
                assert isinstance(agent.renderer, renderer_type)
                assert agent.receipt["document"]["runtime_parser"] == parser_identity
            for decision in history:
                assert (decision.policy_index, decision.action) in decision.legal
                assert np.isfinite(decision.neg_efe).all() and np.isclose(decision.q_pi.sum(), 1)
            decisions[f"{entry.name}/{players}"] = len(history)
    assert decisions
    return decisions


def _receipt_checks() -> None:
    from gnn_cards.bench.compare import main as compare
    from gnn_cards.bench.report import environment_manifest
    from gnn_cards.validation.war_golden import GOLDEN_PATH
    from gnn_cards.validation.war_golden import main as validate_war

    # An installed package must never mistake the caller's Git tree for its own source.
    with chdir(ROOT):
        identity = environment_manifest()
    assert identity.git_revision is None
    assert identity.package_version == metadata.version("gnn-cards")
    assert re.fullmatch(r"[0-9a-f]{64}", identity.package_source_sha256 or "")

    receipt = Path("compare.json")
    assert compare([
        "--game", "kuhn", "--agents", "gnn,rule-informed", "--reference", "rule-informed",
        "--deals", "4", "--root-seed", "7", "--bootstrap-resamples", "20", "--out", str(receipt),
    ]) == 0
    report = json.loads(receipt.read_text(encoding="utf-8"))["receipt"]
    assert report["status"] == "ran" and report["sample_size"] > 0
    assert report["environment"]["package_source_sha256"] == identity.package_source_sha256

    original_hash = _sha256(GOLDEN_PATH)
    assert validate_war(["--samples", "2"]) == 1
    assert validate_war(["--samples", "2", "--out", "war.json"]) == 0
    assert validate_war(["--samples", "2", "--check", "--out", "war.json"]) == 0
    assert _sha256(GOLDEN_PATH) == original_hash


def _probe(mode: str) -> dict[str, Any]:
    import gnn

    import gnn_cards
    from gnn_cards.dashboard.model_inspection import inspect_model, inspect_tensor, list_models

    package = Path(gnn_cards.__file__).resolve()
    assert package.is_relative_to(Path(sys.prefix).resolve())
    assert not package.is_relative_to(ROOT / "src")
    assert package.with_name("py.typed").is_file()
    assert gnn_cards.__version__ == metadata.version("gnn-cards")
    expected_pin = json.loads(
        package.parent.joinpath("gnn/examples/gnn-pin.json").read_text(encoding="utf-8")
    )
    assert gnn.__version__ == expected_pin["tag"].removeprefix("v")
    upstream_site = Path(gnn.__file__).resolve().parent.parent
    for filename, expected in expected_pin["parser_files"].items():
        assert _sha256(upstream_site / Path(filename).relative_to("src")) == expected, filename
    parser_identity = {
        "distribution": "generalized-notation-notation",
        "version": gnn.__version__,
        "commit": expected_pin["commit"],
    }

    results: dict[str, Any] = {
        "python": sys.version.split()[0],
        "distribution": gnn_cards.__version__,
        "numpy": metadata.version("numpy"),
        "gnn": gnn.__version__,
        "decisions": _play("pymdp" if mode == "aif" else "numpy", parser_identity),
    }
    if mode == "aif":
        results["pymdp"] = metadata.version("inferactively-pymdp")
        results["jax"] = metadata.version("jax")
    else:
        models = {model["id"] for model in list_models()}
        assert {"kuhn-play", "kuhn_aif_p1", "baccarat_aif_p1", "blackjack_aif_p1",
                "leduc_aif_p1"}.issubset(models)
        for model_id in models:
            model = inspect_model(model_id)
            assert model["tensors"]
            inspect_tensor(model_id, model["tensors"][0]["id"])
        results["dashboard"] = _dashboard(models)
        results["models"] = len(models)
        if mode == "default":
            _receipt_checks()
    return results


def _check_archive_scope(wheel: Path, sdist: Path) -> None:
    with tarfile.open(sdist, "r:gz") as source:
        prefix = sdist.name.removesuffix(".tar.gz")
        members = {}
        for member in source:
            path = PurePosixPath(member.name)
            assert path.parts[:1] == (prefix,) and ".." not in path.parts, member.name
            if member.isdir() and path.parts == (prefix,):
                continue
            relative = path.relative_to(prefix)
            assert relative.parts[0] in SDIST_DIRECTORIES or relative.as_posix() in (
                SDIST_FILES | {".gitignore", "PKG-INFO"}
            ), f"Unexpected sdist member: {relative}"
            assert member.isfile() or member.isdir(), member.name
            members[relative.as_posix()] = member
        for filename in sorted(SDIST_FILES):
            assert filename in members, f"Missing sdist member: {filename}"
            file = source.extractfile(members[filename])
            assert file is not None, filename
            with file:
                assert file.read() == (ROOT / filename).read_bytes(), filename

    with ZipFile(wheel) as binary:
        package, version, _ = wheel.name.split("-", 2)
        for filename in binary.namelist():
            path = PurePosixPath(filename)
            assert ".." not in path.parts and path.parts[0] in (
                "gnn_cards", f"{package}-{version}.dist-info",
            ), f"Unexpected wheel member: {filename}"


def _build_and_check(uv: str, output: Path) -> tuple[Path, Path]:
    _run([uv, "build", "--no-sources", "--out-dir", str(output)], ROOT)
    wheel, = output.glob("*.whl")
    sdist, = output.glob("*.tar.gz")
    _check_archive_scope(wheel, sdist)
    _run([uv, "tool", "run", "--from", TWINE, "twine", "check", "--strict",
          str(wheel), str(sdist)], ROOT)
    (output / "SHA256SUMS").write_text(
        "".join(f"{_sha256(path)}  {path.name}\n" for path in (wheel, sdist)), encoding="utf-8",
    )
    return wheel, sdist


def _verify(uv: str, output: Path, *, link_mode: str) -> None:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)["project"]
    for filename in ("codemeta.json", ".zenodo.json"):
        sidecar = json.loads((ROOT / filename).read_text(encoding="utf-8"))
        assert sidecar["version"] == project["version"], filename
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert re.search(rf"(?m)^version: {re.escape(project['version'])}$", citation)

    supported_pythons = tuple(match[1] for classifier in project["classifiers"]
                              if (match := re.fullmatch(
                                  r"Programming Language :: Python :: (\d+\.\d+)", classifier,
                              )))
    minimum, = (match[1] for requirement in project["dependencies"]
                if (match := re.fullmatch(r"numpy\s*>=\s*([0-9.]+)", requirement)))
    wheel, sdist = _build_and_check(uv, output / "dist")
    floor = supported_pythons[0]
    lanes = [
        (version, artifact, "default")
        for version in supported_pythons for artifact in (wheel, sdist)
    ]
    lanes.extend([(floor, wheel, "minimum-numpy"), (floor, wheel, "aif")])
    reports = {}
    for version, artifact, mode in lanes:
        kind = "wheel" if artifact == wheel else "sdist"
        label = f"{version}-{kind}-{mode}"
        print(f"Checking installed {kind} on CPython {version} ({mode})", flush=True)
        with TemporaryDirectory(prefix="cardference-install-") as directory:
            workspace = Path(directory).resolve()
            environment = workspace / ".venv"
            _run([uv, "venv", "--python", version, str(environment)], workspace)
            python = str(_wheel_python(environment))
            requirement = f"{artifact}[aif]" if mode == "aif" else str(artifact)
            requirements = [requirement]
            if mode == "minimum-numpy":
                requirements.append(f"numpy=={minimum}")
            _run([uv, "pip", "install", "--link-mode", link_mode, "--python", python,
                  *requirements], workspace)
            _run([uv, "pip", "check", "--python", python], workspace)
            result = _run(
                [python, "-B", "-I", str(SCRIPT), "--probe", mode], workspace, capture=True,
            )
            # The benchmark and fixture CLIs also print human-readable summaries.
            reports[label] = json.loads(result.splitlines()[-1])
            reports[label]["artifact"] = artifact.name
            assert reports[label]["distribution"] == project["version"]
            assert reports[label]["python"].startswith(f"{version}.")
            if version == floor and mode == "default" and artifact == wheel:
                config = workspace / "consumer-mypy.ini"
                config.write_text("[mypy]\n", encoding="utf-8")
                _run([sys.executable, "-m", "mypy", "--strict", "--no-incremental",
                      "--cache-dir", os.devnull, "--config-file", str(config),
                      "--python-executable", python, "-c", TYPE_CHECK], workspace)

    receipt = {
        "schema_version": "cardference-package-check/v1",
        "version": project["version"],
        "source_commit": _run(["git", "rev-parse", "HEAD"], ROOT, capture=True),
        "source_dirty": bool(_run(["git", "status", "--porcelain"], ROOT, capture=True)),
        "uv": _run([uv, "--version"], ROOT, capture=True),
        "twine": TWINE,
        "install_link_mode": link_mode,
        "artifacts": {
            path.name: {"bytes": path.stat().st_size, "sha256": _sha256(path)}
            for path in wheel.parent.iterdir() if path != wheel.parent / "SHA256SUMS"
        },
        "installed": reports,
    }
    (output / "release-check.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / ".cache/package")
    parser.add_argument("--uv", default="uv", help="path to the project's pinned uv executable")
    parser.add_argument("--link-mode", choices=INSTALL_LINK_MODES,
                        help="how uv installs files from its cache (default: copy)")
    parser.add_argument("--probe", choices=("default", "minimum-numpy", "aif"),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe is not None:
        print(json.dumps(_probe(args.probe), allow_nan=False))
        return 0
    link_mode = args.link_mode or os.environ.get("CARDFERENCE_PACKAGE_LINK_MODE", "copy")
    if link_mode not in INSTALL_LINK_MODES:
        parser.error("CARDFERENCE_PACKAGE_LINK_MODE must be 'copy' or 'hardlink'")
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="run-", dir=output))
    print(f"Package artifacts and check receipt: {run}", flush=True)
    try:
        _verify(args.uv, run, link_mode=link_mode)
    except subprocess.CalledProcessError as exc:
        if exc.stdout:
            print(exc.stdout, file=sys.stderr)
        if exc.stderr:
            print(exc.stderr, file=sys.stderr)
        print(f"Package check failed: {exc}", file=sys.stderr)
        return 1
    print(f"Package check passed: {run / 'release-check.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
