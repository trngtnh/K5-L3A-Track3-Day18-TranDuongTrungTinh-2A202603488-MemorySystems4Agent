from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    build_offline_reply,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """CP3: Advanced Agent with short-term, persistent `User.md`, and compact memory.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_scopes: dict[str, list[str]] = {}
        self._last_updated_keys: list[str] = []

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    @staticmethod
    def _scoped_thread_id(user_id: str, thread_id: str) -> str:
        return f"{user_id}::{thread_id}"

    def _register_scope(self, user_id: str, thread_id: str) -> str:
        scoped = self._scoped_thread_id(user_id, thread_id)
        scopes = self._thread_scopes.setdefault(thread_id, [])
        if scoped not in scopes:
            scopes.append(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and optional live mode."""

        if self.langchain_agent is not None and not self.force_offline:
            raise NotImplementedError("Live mode is optional and not configured in this offline run.")
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scopes = self._thread_scopes.get(thread_id, ())
        return sum(self.compact_memory.compaction_count(scoped) for scoped in scopes)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic offline path: extract -> persist -> append -> measure -> answer."""

        updates = extract_profile_updates(message)
        self._last_updated_keys = list(updates.keys())
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        scoped = self._register_scope(user_id, thread_id)
        self.compact_memory.append(scoped, "user", message)

        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response_text = self._offline_response(user_id, thread_id, message)
        self._last_updated_keys = []

        self.compact_memory.append(scoped, "assistant", response_text)

        turn_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate prompt tokens carried into one turn: User.md + summary + recent."""

        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(self._scoped_thread_id(user_id, thread_id))
        summary_text = str(ctx["summary"])
        recent = ctx["messages"]
        return (
            estimate_tokens(profile_text)
            + estimate_tokens(summary_text)
            + sum(estimate_tokens(m["content"]) for m in recent)  # type: ignore[index]
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Generate a deterministic answer using persisted `User.md` and thread context."""

        facts = self.profile_store.facts(user_id)
        if not facts:
            raw_profile = self.profile_store.read_text(user_id)
            if raw_profile.strip():
                facts = extract_profile_updates(raw_profile)

        ctx = self.compact_memory.context(self._scoped_thread_id(user_id, thread_id))
        return build_offline_reply(
            message,
            facts,
            summary=str(ctx["summary"]),
            recent_messages=ctx["messages"],  # type: ignore[arg-type]
            updated_keys=self._last_updated_keys,
        )

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
