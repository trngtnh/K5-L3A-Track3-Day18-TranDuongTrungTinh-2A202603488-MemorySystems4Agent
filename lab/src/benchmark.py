from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of conversations in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 1.0 if all expected substrings match, 0.5 if partial, 0.0 if none/empty."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if item and _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Compute a deterministic offline heuristic quality score in [0, 5].

    Formula:
    - Empty response -> 0.0
    - Coverage term (0..4): 4.0 * (matched_expected / len(expected)) if expected else 0.0
    - Clarity/conciseness term (0..1):
      +0.5 for non-refusal response with length >= 8 chars (or +0.25 for polite refusal >= 12 chars)
      +0.5 if at least one expected fact matched and 10 <= len(response) <= 600 chars
    """

    cleaned = unicodedata.normalize("NFC", answer or "").strip()
    if not cleaned:
        return 0.0

    norm_answer = cleaned.casefold()
    matched = sum(1 for item in expected if item and _norm(item) in norm_answer) if expected else 0
    coverage = (matched / len(expected)) if expected else 0.0
    score = 4.0 * coverage

    is_refusal = any(cue in norm_answer for cue in ("chưa có thông tin", "không biết", "chưa rõ"))
    if not is_refusal and len(cleaned) >= 8:
        score += 0.5
    elif is_refusal and len(cleaned) >= 12:
        score += 0.25

    if matched > 0 and 10 <= len(cleaned) <= 600:
        score += 0.5

    return round(min(5.0, max(0.0, score)), 4)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent across conversations using fresh recall threads per question."""

    del config  # Protocol relies on isolated agent instance provided by caller.
    users = list(dict.fromkeys(str(conv["user_id"]) for conv in conversations))
    before_sizes = {user: int(agent.memory_file_size(user)) for user in users}

    used_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv["id"])
        train_thread = f"{conv_idx}:{conv_id}:train"
        used_threads.append(train_thread)

        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_idx}:{conv_id}:recall:{q_idx}"
            used_threads.append(recall_thread)
            question = str(item["question"])
            expected = [str(exp) for exp in item.get("expected_contains", [])]

            reply = agent.reply(user_id, recall_thread, question)
            answer = str(reply.get("response", ""))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    after_sizes = {user: int(agent.memory_file_size(user)) for user in users}
    memory_growth_bytes = sum(after_sizes[user] - before_sizes[user] for user in users)

    agent_tokens_only = sum(int(agent.token_usage(tid)) for tid in used_threads)
    prompt_tokens_processed = sum(int(agent.prompt_token_usage(tid)) for tid in used_threads)
    compactions = sum(int(agent.compaction_count(tid)) for tid in used_threads)

    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-flavored Markdown table."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table, headers=headers, tablefmt="github")


def _run_suite(suite_title: str, conversations: list[dict[str, Any]], base_config: LabConfig) -> str:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        base_cfg = replace(base_config, state_dir=tmp_root / "baseline", live_mode=False)
        adv_cfg = replace(base_config, state_dir=tmp_root / "advanced", live_mode=False)

        baseline = BaselineAgent(base_cfg, force_offline=True)
        advanced = AdvancedAgent(adv_cfg, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, base_cfg),
            run_agent_benchmark("Advanced", advanced, conversations, adv_cfg),
        ]
        return f"### {suite_title}\n\n{format_rows(rows)}"


def main() -> None:
    """Run both Standard and Long-Context Stress offline benchmark suites."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    print(_run_suite("Standard Benchmark (conversations.json)", standard, config))
    print()
    print(_run_suite("Long-Context Stress Benchmark (advanced_long_context.json)", stress, config))


if __name__ == "__main__":
    main()
