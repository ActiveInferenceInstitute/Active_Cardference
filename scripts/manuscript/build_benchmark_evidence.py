"""Verify raw study receipts and generate reader-facing evidence and tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
from itertools import combinations
from pathlib import Path
from typing import Any

from gnn_cards.agents.rules.decision import DECISION_GAMES
from gnn_cards.bench.report import sha256_digest
from gnn_cards.bench.study import RATED_GAMES, SCHEMA_VERSION
from gnn_cards.bench.tournament import DEFAULT_POLICIES
from gnn_cards.games import available_games, read_game_declaration

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src/gnn_cards"
GOLDEN = "src/gnn_cards/validation/golden"
POLICIES = list(DEFAULT_POLICIES)


def require(condition: Any, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _reject_constant(token: str) -> None:
    raise ValueError(f"Nonfinite JSON number {token}")


def load(path: Path) -> tuple[dict[str, Any], str]:
    data = path.read_bytes()
    return json.loads(data, parse_constant=_reject_constant), sha(data)


def _sources(rows: dict[str, str]) -> None:
    require(rows, "Source inventory is missing")
    for path, digest in rows.items():
        file = PACKAGE / path
        require(file.resolve().is_relative_to(PACKAGE) and not file.is_symlink()
                and sha(file.read_bytes()) == digest, f"Source bytes changed: {path}")


def _settings() -> set[tuple[str, int]]:
    return {
        (game, size) for game in available_games() if game in DECISION_GAMES
        for low, high in [read_game_declaration(game).player_bounds]
        for size in range(low, high + 1)
    }


def _same(a: float, b: float) -> bool:
    return math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-10)


def _interval(value: dict[str, Any], mean: float, count: int) -> None:
    require(value["blocks"] == count and _same(value["estimate"], mean)
            and value["low"] <= value["high"] and 0 < value["confidence"] < 1,
            "Recorded interval or point estimate differs from matched observations")


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def _command(command: list[str], output: str) -> list[str]:
    command = list(command)
    command[command.index("--out") + 1] = output
    return command


def _pick(row: dict[str, Any], *keys: str) -> dict[str, Any]:
    return {key: row[key] for key in keys}


def _policy_sources(game: str, provenance: dict[str, Any]) -> None:
    document = PACKAGE / f"gnn/templates/{game}_play.gnn.md"
    checkpoint = PACKAGE / "agents/checkpoints/decision_policies.json"
    require(sha(document.read_bytes()) == provenance["gnn"]["document_sha256"],
            f"GNN declaration differs for {game}")
    require(sha(checkpoint.read_bytes()) == provenance["neural-rl"]["sha256"],
            f"Neural checkpoint differs for {game}")


def _focal(row: dict[str, Any], deals: int) -> dict[str, Any]:
    config = row["config"]
    game, players = config["game"], config["players"]
    reference = config["reference"]
    blocks = row["blocks"]
    require(row["status"] == "ran" and config["policies"] == POLICIES
            and config["opponents"] == ["rule-stochastic"] * (players - 1)
            and config["deals"] == len(blocks) == deals and reference == "rule-informed"
            and row["episodes"] == deals * players * len(POLICIES)
            and read_game_declaration(game).digest == row["game_declaration_sha256"]
            and sha256_digest(blocks) == row["paired_payoffs_sha256"],
            f"Unexpected focal protocol or identity for {game}/{players}")
    _sources(row["source_sha256"])
    _policy_sources(game, row["policy_provenance"])
    means: dict[str, list[float]] = {policy: [] for policy in POLICIES}
    for index, block in enumerate(blocks):
        require(block["block"] == index and set(block["focal_payoffs"]) == set(POLICIES),
                f"Incomplete focal block for {game}/{players}")
        for policy in POLICIES:
            values = block["focal_payoffs"][policy]
            require(len(values) == players and all(map(math.isfinite, values)),
                    f"Invalid focal payoff for {game}/{players}")
            means[policy].append(_mean(values))
    require([item["policy"] for item in row["summaries"]] == POLICIES,
            "Unexpected focal summary order")
    for item in row["summaries"]:
        policy = item["policy"]
        _interval(item["raw_payoff"], _mean(means[policy]), deals)
        if policy != reference:
            contrast = item["contrast"]
            _interval(contrast["candidate_minus_reference"],
                      _mean(means[policy]) - _mean(means[reference]), deals)
            require(0 <= contrast["pvalue"] <= contrast["holm_pvalue"] <= 1,
                    "Invalid Holm adjustment")
    pairs = row["pairwise_focal"]
    require([(pair["policy_a"], pair["policy_b"]) for pair in pairs]
            == list(combinations(POLICIES, 2)), "Incomplete focal pair list")
    for pair in pairs:
        difference = _mean(means[pair["policy_a"]]) - _mean(means[pair["policy_b"]])
        _interval(pair["a_minus_b"], difference, deals)
    return {"game": game, "players": players, "blocks": deals, "reference": reference,
            "opponents": config["opponents"], **_pick(
                row, "episodes", "outcome_units", "summaries", "pairwise_focal",
                "paired_payoffs_sha256", "game_declaration_sha256", "policy_provenance",
            )}


def _head_to_head(row: dict[str, Any], deals: int) -> dict[str, Any]:
    game = row["game"]
    pairs = row["pairs"]
    blocks = row["blocks"]
    model = row["rating_model"]
    require(game in RATED_GAMES and row["players"] == 2 and row["deals"] == len(blocks) == deals
            and row["episodes"] == 2 * deals * len(pairs)
            and [(pair["policy_a"], pair["policy_b"]) for pair in pairs]
            == list(combinations(POLICIES, 2))
            and sha256_digest(blocks) == row["paired_outcomes_sha256"]
            and read_game_declaration(game).digest == row["game_declaration_sha256"],
            f"Unexpected rating protocol or identity for {game}")
    require(all(row["block"] == index and len(row["scores_a"]) == len(pairs)
                and len(row["payoffs_a"]) == len(pairs) for index, row in enumerate(blocks)),
            f"Incomplete rating blocks for {game}")
    for index, pair in enumerate(pairs):
        scores = []
        payoffs = []
        for block in blocks:
            block_payoff = block["payoffs_a"][index]
            block_score = block["scores_a"][index]
            require(len(block_payoff) == len(block_score) == 2
                    and all(map(math.isfinite, block_payoff))
                    and block_score == [0.5 if abs(x) <= 5e-10 else float(x > 0)
                                        for x in block_payoff], f"Invalid rating scores for {game}")
            scores.extend(block_score)
            payoffs.extend(block_payoff)
        require([scores.count(x) for x in (1, 0.5, 0)]
                == [pair["wins_a"], pair["draws"], pair["losses_a"]],
                f"Rating outcome totals differ for {game}")
        _interval(pair["score_a"], _mean(scores), deals)
        _interval(pair["payoff_a"], _mean(payoffs), deals)
    ratings = row["ratings"]
    require([item["policy"] for item in ratings] == POLICIES
            and all(item["low"] <= item["high"] for item in ratings)
            and _same(_mean([item["elo"] for item in ratings]), model["center"]),
            f"Invalid centered ratings for {game}")
    return {"rating_center": model["center"], **_pick(
        row, "game", "players", "deals", "episodes", "ratings", "pairs", "outcome_units",
        "rating_model", "paired_outcomes_sha256",
    )}


def _report_header(raw: dict[str, Any], raw_sha: str, rng: dict[str, Any],
                   base: str, output: str, checks: list[str]) -> dict[str, Any]:
    return {
        "generated_by": (
            "uv run --locked python scripts/manuscript/build_benchmark_evidence.py "
            "--study /tmp/cardference-policy-study.json --cost /tmp/cardference-cost.json "
            f"--source-base {base} --out-dir ."
        ),
        "root_seed": rng["root_seed"], "bit_generator": rng["bit_generator"],
        "source_base": base, "raw_receipt_sha256": raw_sha,
        "command": _command(raw["command"], output),
        "checks": {"acceptance": [{"rule": check, "passed": True} for check in checks]},
    }


def performance(raw: dict[str, Any], raw_sha: str, base: str) -> dict[str, Any]:
    config = raw["config"]
    require(raw["schema_version"] == SCHEMA_VERSION and config["policies"] == POLICIES
            and config["games"] == ["all"] and config["h2h_deals"] >= 2,
            "Expected the complete published performance protocol")
    _sources(raw["provenance"]["benchmark_source_sha256"])
    focal = [_focal(row, config["focal_deals"]) for row in raw["focal"]]
    ratings = [_head_to_head(row, config["h2h_deals"]) for row in raw["head_to_head"]]
    expected = _settings()
    require(len(focal) == len(expected) and {(r["game"], r["players"]) for r in focal} == expected
            and len(ratings) == len(RATED_GAMES) and {r["game"] for r in ratings} == RATED_GAMES,
            "Incomplete game or rating coverage")
    totals = raw["validation"]
    require(totals["focal_game_configurations"] == len(focal)
            and totals["focal_blocks"] == sum(row["blocks"] for row in focal)
            and totals["focal_episodes"] == sum(row["episodes"] for row in focal)
            and totals["head_to_head_games"] == len(ratings)
            and totals["head_to_head_episodes"] == sum(row["episodes"] for row in ratings)
            and totals["payoff_data_sha256"] == sha256_digest({
                "focal": [row["paired_payoffs_sha256"] for row in focal],
                "head_to_head": [row["paired_outcomes_sha256"] for row in ratings],
            }), "Totals or payoff fingerprints disagree with the raw receipt")
    environment = dict(raw["provenance"]["environment"])
    if environment.get("git_revision") != base:
        environment["git_revision"] = None
    directions = {policy: {"higher": 0, "lower": 0} for policy in POLICIES
                  if policy != config["reference"]}
    for row in focal:
        for item in row["summaries"]:
            contrast = item.get("contrast")
            if contrast and contrast["holm_pvalue"] <= .05:
                value = contrast["candidate_minus_reference"]["estimate"]
                if value:
                    directions[item["policy"]]["higher" if value > 0 else "lower"] += 1
    uno, = [row for row in ratings if row["game"] == "uno"]
    uno_pair, = [pair for pair in uno["pairs"]
                 if (pair["policy_a"], pair["policy_b"]) == ("gnn", "neural-rl")]
    return {
        "schema_version": "cardference-benchmark-study-evidence-v1",
        **_report_header(raw, raw_sha, raw["provenance"]["rng"], base,
                         "/tmp/cardference-policy-study.json", [
                             "All declared decision configurations and eligible rating pools ran",
                             "Focal blocks, policy sources, means, and ordered payoffs verified",
                             "Seat-swapped score blocks, pair counts, and rating centers verified",
                         ]),
        "environment": environment, "policies": POLICIES, "config": config,
        "seed_domains": raw["provenance"]["seed_domains"],
        "source_sha256": raw["provenance"]["benchmark_source_sha256"],
        "summary": {"policies": len(POLICIES), "reference_directions": directions,
                    "holm_alpha": .05, **totals,
                    "uno_gnn_vs_neural": _pick(uno_pair, "wins_a", "draws", "losses_a")},
        "focal": focal, "head_to_head": ratings, "rating_scope": raw["rating_scope"],
    }


def _quantiles(value: dict[str, Any], expected: int | None = None) -> None:
    count = value["n"]
    require(type(count) is int and count > 0 and (expected is None or count == expected)
            and 0 <= value["min"] <= value["p50"] <= value["p95"] <= value["max"]
            and value["min"] <= value["mean"] <= value["max"], "Invalid timing summary")


def _inventory(game: str, policy: str, row: dict[str, Any]) -> None:
    arrays = row["arrays"]
    entries = row["fixed_model_entries"] + row["learned_parameters"]
    require(entries == sum(array["elements"] for array in arrays)
            and all(math.prod(a["shape"]) == a["elements"] for a in arrays)
            and row["runtime_trainable_parameters"] == 0, "Invalid parameter inventory")
    if policy == "gnn":
        document = PACKAGE / f"gnn/templates/{game}_play.gnn.md"
        require(row["learned_parameters"] == 0 and row["fixed_model_entries"] > 0
                and row["fixed_model_bytes"] == sum(array["bytes"] for array in arrays)
                and row["document_sha256"] == sha(document.read_bytes()),
                f"Unexpected GNN arrays for {game}")
    elif policy == "neural-rl":
        checkpoint = PACKAGE / "agents/checkpoints/decision_policies.json"
        learned = row["hidden_units"] * (row["features_per_action"] + 2)
        require(row["fixed_model_entries"] == 0
                and row["learned_parameters"] == learned
                and row["learned_weight_bytes"] == sum(array["bytes"] for array in arrays)
                and row["checkpoint"]["sha256"] == sha(checkpoint.read_bytes()),
                f"Unexpected neural arrays for {game}")
    else:
        require(entries == 0, f"Unexpected numeric model arrays for {policy}")


def compute(raw: dict[str, Any], raw_sha: str, base: str) -> dict[str, Any]:
    config = raw["config"]
    require(raw["schema"] == 1 and raw["status"] == "ran" and config["all_seat_counts"]
            and config["policies"] == POLICIES and config["warmup_deals"] > 0,
            "Expected the complete published timing protocol")
    _sources(raw["source_sha256"])
    rows = [row for row in raw["games"] if row["status"] == "measured"]
    war, = [row for row in raw["games"] if row["game"] == "war"]
    require(len(rows) + 1 == len(raw["games"]) and war["status"] == "automatic"
            and not war["policies"] and war["contexts"] == 0 and len(rows) == len(_settings())
            and {(row["game"], row["players"]) for row in rows} == _settings(),
            "Incomplete timing coverage")
    learned, fixed, medians = set(), [], []
    for row in rows:
        game, count = row["game"], row["contexts"]
        require(row["deals"] == config["deals"] and row["warmup_deals"] == config["warmup_deals"]
                and sum(row["contexts_per_seat"]) == count
                and read_game_declaration(game).digest == row["game_declaration_sha256"]
                and re.fullmatch(r"[0-9a-f]{64}", row["context_sha256"])
                and [item["policy"] for item in row["policies"]] == POLICIES,
                f"Timing configuration differs for {game}")
        _quantiles(row["candidate_counts"], count)
        for item in row["policies"]:
            policy, inventory = item["policy"], item["inventory"]
            _quantiles(item["decision_wall_ms"], count)
            _quantiles(item["decision_cpu_ms"], count)
            _inventory(game, policy, inventory)
            if policy == "gnn":
                fixed.append(inventory["fixed_model_entries"])
                medians.append(item["decision_wall_ms"]["p50"])
            elif policy == "neural-rl":
                learned.add(inventory["learned_parameters"])
    neural_weights, = learned
    environment = dict(raw["environment"])
    if environment.get("git_revision") != base:
        environment["git_revision"] = None
    return {
        "schema_version": "cardference-policy-cost-evidence-v1",
        **_report_header(raw, raw_sha, raw["rng"], base, "/tmp/cardference-cost.json", [
            "Every decision configuration supplied shared projected timing contexts",
            "Every candidate timed the same count of observed decisions",
            "Array inventories match the frozen GNN and neural checkpoint",
        ]),
        **_pick(raw, "config", "protocol", "source_sha256", "complexity_symbols",
                "clock_overhead_wall_ms", "clock_overhead_cpu_ms"),
        "environment": environment, "policies": POLICIES, "configurations": rows, "automatic": war,
        "summary": {"configurations": len(rows), "policies": len(POLICIES),
                    "unique_contexts": sum(row["contexts"] for row in rows),
                    "policy_decisions": sum(row["contexts"] for row in rows) * len(POLICIES),
                    "gnn_fixed_min": min(fixed), "gnn_fixed_max": max(fixed),
                    "gnn_median_ms_min": min(medians), "gnn_median_ms_max": max(medians),
                    "neural_weights": neural_weights},
    }


def _estimate(value: dict[str, Any]) -> str:
    return f"{value['estimate']:.4g} [{value['low']:.4g}, {value['high']:.4g}]"


def _table(headers: tuple[str, ...], rows: list[list[Any]]) -> list[str]:
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows], ""]


def markdown(study: dict[str, Any], cost: dict[str, Any]) -> str:
    lines = ["# Strategy study results", "", "Generated by the benchmark evidence builder.", "",
             "See the [study guide](README.md) for the design and reproduction steps.", "",
             "[Matched payoff atlas](../../output/figures/study_paired_payoffs.png) · "
             "[Decision cost atlas](../../output/figures/study_compute_cost.png) · "
             "[Head-to-head ratings](../../output/figures/study_head_to_head.png)", "",
             "## Matched payoffs in each game's native units", "",
             "Bracketed values give pointwise whole-deal bootstrap intervals. The declared "
             "reference contrasts also report within-configuration Holm-adjusted p-values.", ""]
    for row in study["focal"]:
        lines += [f"### {row['game']} · {row['players']} seats", "",
                  f"{row['blocks']} matched deals, {row['episodes']} episodes. "
                  f"Payoffs use {row['outcome_units']}.", ""]
        means = []
        for item in row["summaries"]:
            contrast = item.get("contrast")
            difference = (
                _estimate(contrast["candidate_minus_reference"]) if contrast else "Reference"
            )
            means.append([item["policy"], _estimate(item["raw_payoff"]),
                          difference, f"{contrast['holm_pvalue']:.4g}" if contrast else "—"])
        lines += _table(("Policy", "Focal payoff", "Difference from reference", "Holm p"), means)
        lines += _table(("Policy A", "Policy B", "A minus B"), [
            [pair["policy_a"], pair["policy_b"], _estimate(pair["a_minus_b"])]
            for pair in row["pairwise_focal"]
        ])
    lines += ["## Head-to-head results and separate rating pools", "",
              "Every pair played both seat assignments on each sampled deal. "
              "A draw contributes half a point. Rating intervals use complete deal blocks.", ""]
    for row in study["head_to_head"]:
        lines += [f"### {row['game']} · two seats", ""]
        lines += _table(("Policy", "Elo-scale rating", "Lower", "Upper"), [
            [r["policy"], f"{r['elo']:.1f}", f"{r['low']:.1f}", f"{r['high']:.1f}"]
            for r in row["ratings"]
        ])
        columns = ("Policy A", "Policy B", "A wins", "Draws", "A losses", "A score", "A payoff")
        lines += _table(columns, [
            [p["policy_a"], p["policy_b"], p["wins_a"], p["draws"], p["losses_a"],
             _estimate(p["score_a"]), _estimate(p["payoff_a"])] for p in row["pairs"]
        ])
    lines += ["## Decision timing and parameter inventory", "",
              "The same projected contexts are sent to each policy in a rotated order. "
              "Wall and calling-thread CPU times are descriptive in milliseconds.", ""]
    lines += _table(("Game", "Seats", "Policy", "Contexts", "Wall p50 / p95", "CPU p50 / p95",
                     "Fixed tensor cells", "Learned weights"), [
        [row["game"], row["players"], item["policy"], row["contexts"],
         f"{item['decision_wall_ms']['p50']:.4g} / {item['decision_wall_ms']['p95']:.4g}",
         f"{item['decision_cpu_ms']['p50']:.4g} / {item['decision_cpu_ms']['p95']:.4g}",
         item["inventory"]["fixed_model_entries"], item["inventory"]["learned_parameters"]]
        for row in cost["configurations"] for item in row["policies"]
    ])
    lines += ["## Symbolic work by game and policy", "",
              "These expressions describe the measured implementation and its inputs. "
              "See the [protocol](protocol.md) for the timing boundaries and symbol definitions.",
              ""]
    game_rows = {row["game"]: row for row in cost["configurations"]}
    lines += _table(("Game", "Policy", "Encoding", "Policy scoring", "Legal mask"), [
        [game, item["policy"], item["complexity"]["projection_encoding"],
         item["complexity"]["inference_and_selection"], item["complexity"]["legal_mask"]]
        for game, row in game_rows.items() for item in row["policies"]
    ])
    lines += _table(("Symbol", "Meaning"), [
        [symbol, description] for symbol, description in cost["complexity_symbols"].items()
    ])
    war = cost["automatic"]
    lines += ["## Automatic War", "",
              f"The rules kernel resolved {war['episodes']} seeded deals in "
              f"{war['wall_seconds']:.4g} seconds wall time and "
              f"{war['cpu_seconds']:.4g} CPU seconds. "
              "This series has no policy decisions.", ""]
    lines += ["## Reproduction receipts", "",
              f"- Performance payoff fingerprint `{study['summary']['payoff_data_sha256']}`.",
              f"- Full performance receipt SHA-256 `{study['raw_receipt_sha256']}`.",
              f"- Full timing receipt SHA-256 `{cost['raw_receipt_sha256']}`.", "",
              "```sh", shlex.join(study["command"]), shlex.join(cost["command"]), "```", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--cost", required=True, type=Path)
    parser.add_argument("--source-base", required=True)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.source_base):
        parser.error("--source-base requires a complete Git object ID")
    study, study_sha = load(args.study)
    costs, cost_sha = load(args.cost)
    evidence = performance(study, study_sha, args.source_base)
    timing = compute(costs, cost_sha, args.source_base)
    artifacts = {
        f"{GOLDEN}/benchmark_study.json": json.dumps(evidence, indent=2, allow_nan=False) + "\n",
        f"{GOLDEN}/policy_cost_study.json": json.dumps(timing, indent=2, allow_nan=False) + "\n",
        "docs/benchmarks/results.md": markdown(evidence, timing),
    }
    for name, body in artifacts.items():
        path = args.out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
