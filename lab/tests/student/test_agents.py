from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated offline LabConfig inside `tmp_path` with low compact threshold."""

    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=90,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` supports create/read/edit, user isolation, and path safety."""

    cfg = make_config(tmp_path)
    store = UserProfileStore(cfg.state_dir / "profiles")

    assert store.read_text("alpha") == ""
    assert store.file_size("alpha") == 0

    path = store.write_text("alpha", "Huế và Huế")
    store.write_text("beta", "Quy Nhơn")

    assert path == store.path_for("alpha")
    assert store.read_text("alpha") == "Huế và Huế"
    assert store.edit_text("alpha", "Huế", "Cần Thơ") is True
    assert store.read_text("alpha") == "Cần Thơ và Huế"
    assert store.edit_text("alpha", "không tồn tại", "x") is False
    assert store.read_text("beta") == "Quy Nhơn"
    assert store.file_size("alpha") == len("Cần Thơ và Huế".encode("utf-8"))

    with pytest.raises(ValueError):
        store.path_for("../../escape")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent messages and pinned facts."""

    manager = CompactMemoryManager(threshold_tokens=90, keep_messages=2)
    manager.append("long_thread", "user", "Mình tên là Minh Tuấn.")
    recent_one = "Tin gần nhất thứ nhất."
    recent_two = "Tin gần nhất thứ hai."

    for idx in range(8):
        manager.append(
            "long_thread",
            "user",
            ("Đoạn ngữ cảnh dài để vượt ngưỡng compact token trong kiểm thử. " * 6) + str(idx),
        )
    manager.append("long_thread", "user", recent_one)
    manager.append("long_thread", "assistant", recent_two)

    ctx = manager.context("long_thread")
    assert manager.compaction_count("long_thread") >= 2
    assert ctx["compactions"] == manager.compaction_count("long_thread")
    assert ctx["messages"] == [
        {"role": "user", "content": recent_one},
        {"role": "assistant", "content": recent_two},
    ]
    assert "minh tuấn" in _norm(str(ctx["summary"]))
    assert manager.compaction_count("untouched_thread") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across new thread & restarted instance while Baseline forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    teach = "Mình tên là Bảo Ngọc. Mình đang sống ở Quy Nhơn và làm data scientist."
    baseline.reply("learner", "t_train", teach)
    advanced.reply("learner", "t_train", teach)

    assert "bảo ngọc" in _norm(baseline.reply("learner", "t_train", "Mình tên gì?")["response"])
    assert "bảo ngọc" not in _norm(baseline.reply("learner", "t_fresh", "Mình tên gì?")["response"])
    assert baseline.memory_file_size("learner") == 0

    restarted = AdvancedAgent(cfg, force_offline=True)
    ans = _norm(restarted.reply("learner", "t_fresh", "Mình tên gì, ở đâu và làm nghề gì?")["response"])
    assert "bảo ngọc" in ans and "quy nhơn" in ans and "data scientist" in ans


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt token load of Baseline vs Advanced on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(24):
        turn = ("Phân tích hệ thống memory cho agent với chuỗi hội thoại dài. " * 8) + f"Lượt {idx}."
        baseline.reply("stress_user", "long_case", turn)
        advanced.reply("stress_user", "long_case", turn)

    assert advanced.compaction_count("long_case") > 0
    assert baseline.compaction_count("long_case") == 0
    assert 0 < advanced.prompt_token_usage("long_case") < baseline.prompt_token_usage("long_case")


def test_unseen_correction_noise_and_shared_thread_isolation(tmp_path: Path) -> None:
    """Out-of-dataset check: corrections overwrite old values, noise is ignored, users never leak."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("u_one", "shared", "Mình tên là Gia Huy. Mình đang sống ở Quy Nhơn và làm kỹ sư dữ liệu.")
    agent.reply("u_one", "shared", "Mình không còn ở Quy Nhơn, giờ mình chuyển sang sống ở Berlin.")
    agent.reply("u_one", "shared", "Tokyo chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("u_one", "shared", "Giáo viên chỉ là câu đùa, nghề của mình vẫn là kỹ sư dữ liệu.")
    agent.reply("u_two", "shared", "Mình tên là Thảo Vy. Mình ở Cần Thơ.")

    restarted = AdvancedAgent(cfg, force_offline=True)
    ans_one = _norm(restarted.reply("u_one", "verify", "Hiện tại mình tên gì, ở đâu và làm nghề gì?")["response"])
    assert "gia huy" in ans_one and "berlin" in ans_one and "kỹ sư dữ liệu" in ans_one
    assert "quy nhơn" not in ans_one and "tokyo" not in ans_one and "giáo viên" not in ans_one
    assert "thảo vy" not in ans_one and "cần thơ" not in ans_one

    ans_two = _norm(restarted.reply("u_two", "verify_two", "Mình tên gì và ở đâu?")["response"])
    assert "thảo vy" in ans_two and "cần thơ" in ans_two
    assert "gia huy" not in ans_two and "berlin" not in ans_two
