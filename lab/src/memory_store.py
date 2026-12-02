from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import KNOWN_LOCATIONS, find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}

_QUESTION_PHRASES = (
    "phải không",
    "đúng không",
    "là gì",
    "tên gì",
    "ở đâu",
    "sống ở đâu",
    "làm nghề gì",
    "làm gì",
    "nuôi con gì",
    "con gì",
    "như thế nào",
    "thế nào",
    "món gì",
    "uống gì",
    "nhắc lại giúp",
    "nhắc lại xem",
    "nhắc lại tên",
    "nhắc lại style",
    "thử nhớ",
    "có biết",
    "đâu mới là",
    "hãy mô tả",
    "tóm tắt ngắn",
    "mình là ai",
)

_META_SENTENCE_PREFIXES = (
    "nếu ",
    "đừng ",
    "xong ",
    "sau cuộc",
    "lát nữa",
    "lúc đó",
    "bạn thử ghi nhớ các thông tin trên",
    "bạn nhớ giúp mình là thông tin",
    "bạn thử nhớ lại",
    "mình sẽ còn hỏi lại",
)

_NOISE_CLAUSE_MARKERS = (
    "chỉ là câu đùa",
    "đó chỉ là câu đùa",
    "nói đùa",
    "đùa với",
    "chỉ là nơi đi họp",
    "chỉ là nơi mình vừa bay",
    "bay ra họp",
    "đi họp",
    "công tác",
    "không sống ở",
    "không phải nơi ở",
    "ví dụ cũ",
    "đừng lấy nó làm",
    "đừng nói",
    "thông tin cũ",
    "câu hỏi",
)

_NEGATION_MARKERS = (
    "không còn ở",
    "không ở đó",
    "không còn làm",
    "không còn là",
    "không phải là",
    "không sống ở",
)

_HEDGE_MARKERS = (
    "có lẽ",
    "hình như",
    "chắc là",
    "chắc hẳn",
    "có thể sẽ",
    "đang cân nhắc",
    "đang phân vân",
    "chưa chắc",
    "tạm thời thử",
    "dự định sẽ",
)

_NON_LOCATION_CAPITALIZED = {
    "AI", "MLOps", "Python", "RAG", "User", "Markdown",
    "Backend", "Frontend", "Product", "Startup",
}

_NON_PROFESSION_PREFIXES = (
    "sạch", "việc", "ví dụ", "benchmark", "tăng", "giảm", "mất", "cho",
    "gì", "sao", "thế", "được", "lại", "thêm", "quen", "khó", "bài",
    "người", "nổi", "hơn", "mình", "rõ", "cách", "thử", "cùng", "đó",
)

_DRINK_HINTS = (
    "cà phê", "cafe", "coffee", "trà", "tea", "matcha", "latte", "espresso",
    "bạc xỉu", "sinh tố", "nước ép", "nước cam", "soda", "sữa", "cacao", "bia",
)

_FOOD_HINTS = (
    "mì ", "phở", "bún", "cơm", "bánh", "cháo", "lẩu", "gỏi", "nem", "xôi",
    "pizza", "sushi", "pasta", "steak", "salad", "hủ tiếu",
)

_FILLER_TAIL_PATTERN = re.compile(
    r"\s+(?:cho\s+(?:một|một\s+nhóm|startup|công\s+ty|team).*|"
    r"nhưng\s+đang\s+cố.*|"
    r"mỗi\s+ngày.*|"
    r"như\s+cũ.*|"
    r"vì\s+mình.*|"
    r"nữa\s+nhé.*|"
    r"nhé|nữa|vậy|nha|ạ)\s*$",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically (~4 characters per token, 0 for empty)."""

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return (len(cleaned) + 3) // 4


def _safe_user_dir(user_id: str) -> str:
    """Validate and map a user_id to a collision-free relative folder name."""

    if not isinstance(user_id, str):
        raise ValueError("user_id must be a string")
    raw = unicodedata.normalize("NFC", user_id).strip()
    if not raw or raw in {".", ".."}:
        raise ValueError(f"Unsafe or empty user_id: {user_id!r}")
    if any(bad in raw for bad in ("/", "\\", ":", "\x00")) or ".." in raw:
        raise ValueError(f"Unsafe path characters in user_id: {user_id!r}")

    if re.fullmatch(r"[a-z0-9_-]+", raw) and raw.upper() not in _WINDOWS_RESERVED:
        return raw

    slug = re.sub(r"[^a-z0-9_-]+", "_", raw.lower()).strip("_") or "user"
    if slug.upper() in _WINDOWS_RESERVED:
        slug = f"u_{slug}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    return f"{slug[:32]}_{digest}"


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` profiles."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        """Return the safe `User.md` path under `root_dir` for `user_id`."""

        folder_name = _safe_user_dir(user_id)
        root_resolved = self.root_dir.resolve()
        target = (root_resolved / folder_name / "User.md").resolve()
        if not target.is_relative_to(root_resolved):
            raise ValueError(f"Resolved path escapes root_dir: {target}")
        return target

    def read_text(self, user_id: str) -> str:
        """Read `User.md` content, or empty string if no profile exists yet."""

        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        """Write UTF-8 markdown content to `User.md` and return its path."""

        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        """Replace the first occurrence of `search_text` in `User.md`."""

        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        """Return the current `User.md` size in bytes (0 if absent)."""

        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    def facts(self, user_id: str) -> dict[str, str]:
        """Parse `- key: value` entries from `User.md`."""

        text = self.read_text(user_id)
        parsed: dict[str, str] = {}
        for line in text.splitlines():
            match = re.match(r"^\s*-\s+([a-zA-Z0-9_]+)\s*:\s*(.+?)\s*$", line)
            if match:
                key, value = match.group(1), match.group(2).strip()
                if value:
                    parsed[key] = value
        return parsed

    def _render_profile(self, user_id: str, merged_facts: dict[str, str]) -> str:
        ordered_keys = [k for k in PROFILE_FIELDS if k in merged_facts]
        extra_keys = sorted(k for k in merged_facts if k not in PROFILE_FIELDS)
        lines = [f"# User Profile: {user_id}", ""]
        for key in ordered_keys + extra_keys:
            lines.append(f"- {key}: {merged_facts[key]}")
        return "\n".join(lines) + "\n"

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path | None:
        """Persist extracted facts into `User.md` without clobbering custom profiles."""

        if not updates:
            return None

        existing_raw = self.read_text(user_id)
        existing_facts = self.facts(user_id)
        merged = dict(existing_facts)

        for key, new_val in updates.items():
            clean_val = normalize_text(new_val)
            if not clean_val:
                continue
            if key in {"interests", "response_style"} and key in merged:
                merged[key] = _merge_list_fact(merged[key], clean_val)
            elif key == "pet" and key in merged and clean_val.casefold() in merged[key].casefold():
                continue
            else:
                merged[key] = clean_val

        is_managed_or_empty = not existing_raw.strip() or existing_raw.lstrip().startswith("# User Profile:")
        if is_managed_or_empty:
            return self.write_text(user_id, self._render_profile(user_id, merged))

        # Preserve arbitrary user-provided markdown while updating/appending structured facts.
        for key, value in merged.items():
            old_val = existing_facts.get(key)
            if old_val and old_val != value:
                self.edit_text(user_id, f"- {key}: {old_val}", f"- {key}: {value}")
        missing_lines = [f"- {k}: {v}" for k, v in merged.items() if k not in existing_facts]
        if missing_lines:
            suffix = "\n".join(missing_lines)
            base = existing_raw.rstrip()
            block = f"{base}\n\n## Structured Facts\n{suffix}\n"
            return self.write_text(user_id, block)
        return self.path_for(user_id)


def _merge_list_fact(existing: str, incoming: str, limit: int = 8) -> str:
    """Merge comma/and-separated preference traits without duplicates or unbounded growth."""

    def _parts(text: str) -> list[str]:
        chunks = re.split(r"\s*(?:,|;|\bvà\b)\s*", normalize_text(text))
        return [c.strip(" .:") for c in chunks if c and c.strip(" .:")]

    merged: list[str] = []
    seen: set[str] = set()
    for item in _parts(existing) + _parts(incoming):
        normed = item.casefold()
        if normed not in seen and not any(normed != s and normed in s for s in seen):
            replaced = False
            for idx, prev in enumerate(merged):
                if prev.casefold() in normed and len(item) > len(prev):
                    seen.discard(prev.casefold())
                    merged[idx] = item
                    seen.add(normed)
                    replaced = True
                    break
            if not replaced:
                merged.append(item)
                seen.add(normed)
    return ", ".join(merged[:limit])


def _is_question_sentence(sentence: str) -> bool:
    low = sentence.casefold()
    if "?" in sentence:
        return True
    if any(marker in low for marker in _QUESTION_PHRASES):
        return True
    if re.search(r"\bcó\s+(?:còn\s+)?(?:sống\s+)?ở\b.*\bkhông\b", low):
        return True
    return bool(re.match(r"^(?:có|liệu|hãy|cho\s+mình\s+hỏi)\b", low) and "không" in low)


def _is_meta_sentence(sentence: str) -> bool:
    low = sentence.casefold()
    if any(low.startswith(prefix) for prefix in _META_SENTENCE_PREFIXES):
        return True
    if "chỉ là câu đùa" in low and ("đùa với" in low or "hay là" in low):
        return True
    return False


def _split_positive_clauses(sentence: str) -> list[str]:
    """Split a sentence into affirmative clauses, discarding negated/joke/noise spans."""

    text = normalize_text(sentence)
    text = re.split(r"\bdù\s+trước\s+đó\b", text, maxsplit=1, flags=re.IGNORECASE)[0]
    if re.search(r"\blúc\s+đầu\b", text, re.IGNORECASE) and re.search(
        r"\bnhưng\s+thực\s+ra\b", text, re.IGNORECASE
    ):
        text = re.split(r"\bnhưng\s+thực\s+ra\b", text, maxsplit=1, flags=re.IGNORECASE)[1]

    text = re.split(r"\bchứ\s+không(?:\s+(?:còn|phải))?\b", text, maxsplit=1, flags=re.IGNORECASE)[0]

    major_parts = [p.strip(" .;") for p in re.split(r"[;:]", text) if p.strip(" .;")]
    raw_clauses: list[str] = []
    for part in major_parts:
        sub_parts = [
            c.strip(" .,;")
            for c in re.split(
                r",\s*(?=(?:nhưng|chứ|giờ|hiện(?:\s+tại|\s+ở)?|nghề(?:\s+nghiệp)?|nơi\s+ở|tên\b|mình|tôi|còn\b|và\s+(?:đang|vẫn|hiện)|ưu\s+tiên)\b)",
                part,
                flags=re.IGNORECASE,
            )
            if c.strip(" .,;")
        ]
        refined: list[str] = []
        for sub in sub_parts:
            if "," in sub and any(m in sub.casefold() for m in (*_NOISE_CLAUSE_MARKERS, *_NEGATION_MARKERS)):
                refined.extend(c.strip(" .,;") for c in sub.split(",") if c.strip(" .,;"))
            else:
                refined.append(sub)
        raw_clauses.extend(refined)

    kept: list[str] = []
    for clause in raw_clauses:
        low = clause.casefold()
        if any(marker in low for marker in _NOISE_CLAUSE_MARKERS):
            continue
        if any(marker in low for marker in _NEGATION_MARKERS):
            continue
        if any(marker in low for marker in _HEDGE_MARKERS):
            continue
        if low.startswith(("nếu ", "ví dụ", "nhắc lại", "đừng ")):
            continue
        kept.append(clause)
    return kept


def _clean_captured_phrase(text: str) -> str:
    cleaned = normalize_text(text).strip(" .,:;\"'")
    cleaned = _FILLER_TAIL_PATTERN.sub("", cleaned).strip(" .,:;\"'")
    return cleaned


def _extract_location_from_clause(clause: str) -> str | None:
    low = clause.casefold()
    if any(bad in low for bad in ("quán cà phê", "đi biển", "quỹ đạo", "hội thảo")):
        return None

    update_match = re.search(
        r"(?i:(?:nơi\s+ở|sống|ở)[^.;]*?\btừ\s+.+?\s+sang\s+(?:sống\s+ở\s+|ở\s+)?)"
        r"([^\.,!?;(\n]+)",
        clause,
    )
    if update_match:
        candidate = _clean_captured_phrase(update_match.group(1))
        candidate = re.split(
            r"\s+(?:mỗi|trong|vài|để|nhưng|chứ|và|hiện|đang|từ|cho)\b",
            candidate,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip()
        known = find_known_locations(candidate)
        if known:
            return known[0][0]
        if candidate and candidate[0].isupper():
            return candidate

    residence_pattern = re.compile(
        r"(?i:(?:hiện\s*(?:tại)?\s*(?:mình|tôi|em)?\s*(?:đang\s+)?(?:sống\s+(?:ở|tại)|ở)|"
        r"(?:mình|tôi|em)\s+(?:vẫn\s+|đang\s+|hiện\s+)?(?:sống\s+(?:ở|tại)|ở)|"
        r"chuyển\s+(?:sang|về|tới|đến)\s+(?:sống\s+(?:ở|tại)|ở|tại)|"
        r"nơi\s+ở(?:\s+hiện\s+tại)?\s*(?:là|:)|"
        r"(?:từ\s+tuần\s+này\s+)?(?:mình|tôi)\s+đang\s+làm\s+việc\s+(?:ở|tại))\s+)"
        r"([^\.,!?;(\n]+)"
    )
    match = residence_pattern.search(clause)
    if match:
        candidate = _clean_captured_phrase(match.group(1))
        candidate = re.split(
            r"\s+(?:mỗi|trong|vài|để|nhưng|chứ|và|hiện|đang|từ|cho)\b",
            candidate,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip()
        known = find_known_locations(candidate)
        if known:
            return known[0][0]
        words = candidate.split()
        if (
            words
            and len(words) <= 4
            and all(w[0].isupper() for w in words if w not in {"và"})
            and candidate not in _NON_LOCATION_CAPITALIZED
        ):
            return candidate

    for loc, pos in find_known_locations(clause):
        prefix = clause[:pos].casefold().rstrip()
        if prefix.endswith(("ở", "tại", "sống ở", "sống tại", "nơi ở là")):
            return loc
    return None


def _extract_profession_from_clause(clause: str) -> str | None:
    low = clause.casefold()
    if any(
        skip in low
        for skip in (
            "giống case",
            "như case",
            "câu đùa",
            "nhắc lại nghề",
            "làm việc từ xa",
            "làm việc ở",
            "thông tin nghề nghiệp",
            "gồm tên",
        )
    ):
        return None

    explicit = re.search(
        r"(?:nghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?(?:\s+của\s+(?:mình|tôi))?\s*(?:thì\s+)?(?:vẫn\s+là|hiện\s+là|là|:)|"
        r"\bnghề\s+(?!nghiệp\b)|"
        r"công\s+việc(?:\s+hiện\s+tại)?\s*(?:là|:)|"
        r"(?:(?:mình|tôi|em)\s+(?:vẫn\s+|đang\s+|hiện\s+)?(?:làm\s+nghề|làm)\b|(?:^|và\s+)(?:đang\s+|hiện\s+)?làm\b)|"
        r"\bchuyển\s+sang\s+(?:làm\s+)?)\s*([^\.,!?;(\n]+)",
        clause,
        re.IGNORECASE,
    )
    if not explicit:
        return None

    candidate = _clean_captured_phrase(explicit.group(1))
    candidate = re.split(
        r"\s+(?:và\s+(?:đang|thích|nơi|còn)|để\s+|cho\s+(?:một|startup|team|công\s+ty)|ở\s+|vì\s+)\b",
        candidate,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    if not candidate:
        return None
    cand_low = candidate.casefold()
    if cand_low.startswith(_NON_PROFESSION_PREFIXES):
        return None
    if cand_low in {"làm", "việc", "ở", "gì", "công việc", "nghiệp", "nghiệp mới"}:
        return None
    if any(loc.casefold() == cand_low for loc in KNOWN_LOCATIONS):
        return None
    if len(candidate) > 60:
        return None
    return candidate


def _extract_name_from_clause(clause: str) -> str | None:
    low = clause.casefold()
    if any(skip in low for skip in ("corgi", "chó", "mèo", "phi hành gia", "thú cưng", "bé ")):
        if "mình tên" not in low and "tôi tên" not in low and "tên mình" not in low:
            return None

    patterns = (
        r"(?i:(?:mình|tôi|em|anh|chị)\s+tên\s+(?:là\s+)?)([^\.,!?;(\n]+)",
        r"(?i:tên\s+(?:của\s+)?(?:mình|tôi)\s+(?:là\s+)?)([^\.,!?;(\n]+)",
        r"^(?i:tên\s+(?:là\s+)?)([^\.,!?;(\n]+)",
    )
    for pat in patterns:
        match = re.search(pat, clause)
        if not match:
            continue
        raw = _clean_captured_phrase(match.group(1))
        raw = re.split(
            r"\s+(?:và|hiện|đang|ở|làm|nghề|thích|trong|vì|nhưng)\b",
            raw,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip()
        words = raw.split()
        if not words or len(words) > 5 or not words[0][0].isupper():
            continue
        if words[0].casefold() in {"gì", "nào", "ai", "sao", "của", "không", "nhỉ"}:
            continue
        return raw
    return None


def _extract_style_from_clause(clause: str) -> str | None:
    low = clause.casefold()
    if any(
        skip in low
        for skip in (
            "style trả lời mình thích",
            "kiểu trả lời như thế nào",
            "hỏi lại về style",
            "không thích câu trả lời",
            "còn tự nhiên hơn",
            "biết rút pattern",
        )
    ):
        if "hãy trả lời" not in low and "trả lời ngắn" not in low:
            return None

    patterns = (
        r"(?:style\s+trả\s+lời(?:\s+cũng\s+vẫn\s+giữ\s+nguyên)?)\s*(?:là|:|theo)?\s*([^\.,!?;(\n]+)",
        r"(?:hãy\s+|muốn\s+(?:bạn\s+)?|nên\s+)trả\s+lời\s+(?:thành\s+|dưới\s+dạng\s+|theo\s+dạng\s+)?([^\.,!?;(\n]+)",
        r"cách\s+(?:giải\s+thích|trình\s+bày)\s+(?:có\s+)([^\.,!?;(\n]+)",
        r"câu\s+trả\s+lời\s+(?:theo\s+dạng|dưới\s+dạng)\s+([^\.,!?;(\n]+)",
    )
    for pat in patterns:
        match = re.search(pat, clause, re.IGNORECASE)
        if match:
            val = _clean_captured_phrase(match.group(1))
            val = re.sub(
                r"^(?:theo\s+dạng|dưới\s+dạng|thành|là|vẫn\s+là|cũng\s+vẫn\s+giữ\s+nguyên)\s*",
                "",
                val,
                flags=re.IGNORECASE,
            ).strip()
            val = re.split(
                r"\s+(?:khi\s+nói\s+về|nên\s+nếu|hơn\s+là\s+tóm\s+tắt|khi\s+có\s+thể)\b",
                val,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip()
            if (
                val
                and len(val) >= 3
                and val.casefold() not in {"theo dạng", "dưới dạng", "cũng vẫn giữ nguyên", "như thế nào"}
                and "gì" not in val.casefold()
                and "tự nhiên" not in val.casefold()
            ):
                return val

    if any(cue in low for cue in ("trả lời", "giải thích", "cấu trúc", "style", "bullet")):
        traits = []
        if "ngắn gọn" in low or "câu trả lời ngắn" in low or "câu trả lời gọn" in low:
            traits.append("ngắn gọn")
        bullet_m = re.search(r"(\d+\s+bullet|bullet\s+ngắn)", low)
        if bullet_m:
            traits.append(bullet_m.group(1))
        if "ví dụ thực chiến" in low:
            traits.append("có ví dụ thực chiến")
        elif "ví dụ thực tế" in low:
            traits.append("có ví dụ thực tế")
        if "trade-off" in low:
            traits.append("ưu tiên so sánh trade-off")
        if "định lượng" in low:
            traits.append("có phần định lượng")
        if traits:
            return ", ".join(traits)
    return None


def _extract_drink_food_pet_interests(clause: str) -> list[tuple[str, str]]:
    results: list[tuple[str, str]] = []

    drink_m = re.search(
        r"(?:đồ|thức)\s*uống\s*(?:yêu\s*thích|ưa\s*thích|ruột)(?:\s*của\s*mình)?\s*(?:vẫn\s*)?(?:là|:)\s*([^\.,!?;(\n]+)",
        clause,
        re.IGNORECASE,
    )
    if drink_m:
        val = _clean_captured_phrase(drink_m.group(1))
        if val:
            results.append(("favorite_drink", val))
    else:
        drink_act = re.search(r"(?:mình|tôi)\s+(?:vẫn\s+|thích\s+|hay\s+)?uống\s+([^\.,!?;(\n]+)", clause, re.IGNORECASE)
        if drink_act:
            val = _clean_captured_phrase(drink_act.group(1))
            if val and any(h in val.casefold() for h in _DRINK_HINTS):
                results.append(("favorite_drink", val))

    food_m = re.search(
        r"món\s*(?:ăn\s*)?(?:yêu\s*thích|ưa\s*thích|ruột)(?:\s*của\s*mình)?\s*(?:vẫn\s*)?(?:là|:)\s*([^\.,!?;(\n]+)",
        clause,
        re.IGNORECASE,
    )
    if food_m:
        val = _clean_captured_phrase(food_m.group(1))
        if val:
            results.append(("favorite_food", val))
    else:
        food_act = re.search(
            r"(?:mình|tôi)\s+(?:rất\s+)?(?:thích\s+ăn|ăn)\s+([^\.,!?;(\n]+?)(?:\s+và\s+thấy\s+(?:đúng\s+là\s+)?món\s+ruột|$)",
            clause,
            re.IGNORECASE,
        )
        if food_act and ("món ruột" in clause.casefold() or "thích ăn" in clause.casefold()):
            val = _clean_captured_phrase(food_act.group(1))
            if val:
                results.append(("favorite_food", val))

    pet_m = re.search(
        r"(?:mình|tôi)\s+(?:có\s+)?nuôi\s+(?:một\s+)?([^\.,!?;(\n]+)",
        clause,
        re.IGNORECASE,
    )
    if pet_m:
        val = _clean_captured_phrase(pet_m.group(1))
        if val:
            results.append(("pet", val))
    else:
        pet_m2 = re.search(
            r"nhớ\s+(?:con|bé)\s+([a-zA-ZÀ-ỹ]+(?:\s+tên\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*)?)",
            clause,
            re.IGNORECASE,
        )
        if pet_m2:
            results.append(("pet", _clean_captured_phrase(pet_m2.group(1))))

    interest_m = re.search(
        r"(?:(?:mình|tôi)\s+(?:vẫn\s+|rất\s+|đang\s+)?(?:thích(?!\s+hơn\b)|quan\s+tâm(?:\s+nhiều)?\s+(?:đến|tới)))\s+([^\.;(\n]+)",
        clause,
        re.IGNORECASE,
    )
    if interest_m and "không thích" not in clause.casefold():
        raw_int = _clean_captured_phrase(interest_m.group(1))
        raw_int = re.split(
            r"\s+(?:vì|nên|khi|để|và\s+cách\s+(?:giải\s+thích|trình\s+bày))\b",
            raw_int,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip()
        low_int = raw_int.casefold()
        if not any(
            skip in low_int
            for skip in (
                "câu trả lời",
                "cách giải thích",
                "cách trình bày",
                "kiểu khái quát",
                "tin này",
                "góc nhìn",
                "so sánh giữa",
                "style",
                "nén những",
            )
        ):
            items = [x.strip() for x in re.split(r"\s*(?:,|và)\s*", raw_int) if x.strip()]
            tech_items: list[str] = []
            for item in items:
                ilow = item.casefold()
                if any(h in ilow for h in _DRINK_HINTS):
                    results.append(("favorite_drink", item))
                elif any(h in ilow for h in _FOOD_HINTS):
                    results.append(("favorite_food", item))
                elif len(item) <= 45 and not ilow.startswith(("ăn ", "uống ")):
                    tech_items.append(item)
            if tech_items:
                results.append(("interests", ", ".join(tech_items)))

    return results


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts, ignoring questions and noise."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if _is_question_sentence(sentence) or _is_meta_sentence(sentence):
            continue
        for clause in _split_positive_clauses(sentence):
            name = _extract_name_from_clause(clause)
            if name:
                updates["name"] = name

            location = _extract_location_from_clause(clause)
            if location:
                updates["location"] = location

            profession = _extract_profession_from_clause(clause)
            if profession:
                updates["profession"] = profession

            style = _extract_style_from_clause(clause)
            if style:
                updates["response_style"] = (
                    _merge_list_fact(updates["response_style"], style)
                    if "response_style" in updates
                    else style
                )

            for key, value in _extract_drink_food_pet_interests(clause):
                if key in {"interests", "response_style"} and key in updates:
                    updates[key] = _merge_list_fact(updates[key], value)
                else:
                    updates[key] = value
    return updates


def _parse_existing_summary(summary_text: str) -> tuple[dict[str, str], list[str]]:
    pinned: dict[str, str] = {}
    highlights: list[str] = []
    for raw_line in summary_text.splitlines():
        line = raw_line.strip()
        if line.startswith("Pinned facts:"):
            body = line[len("Pinned facts:") :].strip()
            for pair in body.split(";"):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    pinned[k.strip()] = v.strip()
        elif line.startswith("- "):
            highlights.append(line[2:].strip())
    return pinned, highlights


def _condense_text(content: str, max_chars: int = 120) -> str:
    clean = normalize_text(content)
    if not clean:
        return ""
    sentences = split_sentences(clean)
    head = sentences[0] if sentences else clean
    if len(head) > max_chars:
        head = head[: max_chars - 3].rstrip() + "..."
    return head


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a bounded, fact-preserving compact summary of older messages."""

    if not messages:
        return ""

    pinned: dict[str, str] = {}
    highlights: list[str] = []
    seen_highlights: set[str] = set()

    def _add_highlight(text: str) -> None:
        key = text.casefold()
        if text and key not in seen_highlights:
            highlights.append(text)
            seen_highlights.add(key)

    for msg in messages:
        role = str(msg.get("role", "user"))
        content = str(msg.get("content", ""))
        if not content.strip():
            continue
        if role == "system" and ("Pinned facts:" in content or "Highlights:" in content):
            prev_pinned, prev_highlights = _parse_existing_summary(content)
            pinned.update(prev_pinned)
            for item in prev_highlights:
                _add_highlight(item)
            continue

        if role == "user":
            extracted = extract_profile_updates(content)
            for k, v in extracted.items():
                if k in {"interests", "response_style"} and k in pinned:
                    pinned[k] = _merge_list_fact(pinned[k], v)
                else:
                    pinned[k] = v
            _add_highlight(_condense_text(content))
        elif role == "assistant":
            low = content.casefold()
            if not low.startswith("mình đã ghi nhận"):
                _add_highlight(_condense_text(content, max_chars=90))

    limit = max(0, int(max_items))
    if limit == 0:
        kept_highlights: list[str] = []
    elif len(highlights) > limit and limit >= 2:
        kept_highlights = [highlights[0], *highlights[-(limit - 1) :]]
    else:
        kept_highlights = highlights[-limit:] if limit > 0 else []

    sections: list[str] = []
    if pinned:
        fact_str = "; ".join(f"{k}={v}" for k, v in pinned.items())
        sections.append(f"Pinned facts: {fact_str}")
    if kept_highlights:
        sections.append("Highlights:\n" + "\n".join(f"- {item}" for item in kept_highlights))
    return "\n".join(sections)


@dataclass
class CompactMemoryManager:
    """Manage per-thread recent messages, rolling summary, and compaction counts."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        """Append one message and compact older history into summary when over threshold."""

        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        keep = max(0, int(self.keep_messages))
        summary = str(entry["summary"])
        total_tokens = estimate_tokens(summary) + sum(estimate_tokens(m["content"]) for m in messages)

        if len(messages) > keep and total_tokens > self.threshold_tokens:
            older = messages[:-keep] if keep > 0 else list(messages)
            recent = messages[-keep:] if keep > 0 else []
            if older:
                to_summarize = list(older)
                if summary:
                    to_summarize.insert(0, {"role": "system", "content": summary})
                entry["summary"] = summarize_messages(to_summarize)
                entry["messages"] = recent
                entry["compactions"] = int(entry["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        """Return a snapshot of per-thread recent messages, summary, and compaction count."""

        entry = self.state.get(thread_id)
        if entry is None:
            return {"messages": [], "summary": "", "compactions": 0}
        msgs = [dict(m) for m in entry["messages"]]  # type: ignore[index]
        return {
            "messages": msgs,
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        """Return total compactions performed on `thread_id`."""

        entry = self.state.get(thread_id)
        return int(entry["compactions"]) if entry is not None else 0


def _detect_requested_fields(question: str) -> tuple[list[str], bool]:
    """Identify which `PROFILE_FIELDS` are requested by a user message."""

    low = normalize_text(question).casefold()
    if any(low.startswith(p) for p in ("lúc đó ", "sau đó ", "mình sẽ ", "lát nữa mình sẽ ")):
        if "?" not in low:
            return [], False

    is_q = _is_question_sentence(question) or any(
        cue in low
        for cue in (
            "nhắc lại",
            "hãy nhắc",
            "tóm tắt",
            "mô tả ngắn gọn",
            "mình thích kiểu trả lời",
            "đâu mới là",
        )
    )
    if not is_q:
        return [], False

    fields: list[str] = []

    def _add(k: str) -> None:
        if k not in fields:
            fields.append(k)

    if any(w in low for w in ("tên", "là ai")):
        _add("name")
    if any(w in low for w in ("ở đâu", "nơi ở", "đang sống", "còn ở", "sống ở", "nơi mình")):
        _add("location")
    if any(w in low for w in ("nghề", "làm gì", "công việc")):
        _add("profession")
    if any(w in low for w in ("style", "kiểu trả lời", "trả lời như thế nào", "cách trình bày")):
        _add("response_style")
    if any(w in low for w in ("quan tâm", "sở thích", "thích gì", "lĩnh vực")):
        _add("interests")
    if any(w in low for w in ("đồ uống", "thức uống", "uống gì")):
        _add("favorite_drink")
    if any(w in low for w in ("món ăn", "ăn gì")):
        _add("favorite_food")
    if any(w in low for w in ("nuôi con gì", "con gì", "thú cưng", "pet")):
        _add("pet")

    if not fields and any(w in low for w in ("mô tả ngắn gọn", "tóm tắt ngắn", "nhớ gì về mình", "biết gì về mình")):
        fields.extend(["name", "profession", "location", "interests", "response_style"])
    return fields, True


def build_offline_reply(
    message: str,
    facts: dict[str, str],
    summary: str = "",
    recent_messages: list[dict[str, str]] | None = None,
    updated_keys: list[str] | None = None,
) -> str:
    """Generate a deterministic offline reply grounded in current facts and thread context."""

    requested_fields, is_question = _detect_requested_fields(message)
    if not is_question:
        if updated_keys:
            labels = [PROFILE_FIELDS.get(k, k) for k in updated_keys if k in facts]
            if labels:
                return f"Mình đã ghi nhận cập nhật: {', '.join(labels)}."
        return "Mình đã ghi nhận thông tin này trong phiên trò chuyện."

    low = normalize_text(message).casefold()
    parts: list[str] = []

    for key in requested_fields:
        val = facts.get(key)
        if not val:
            continue
        if key == "name":
            parts.append(f"Tên của bạn là {val}.")
        elif key == "location":
            asked_locs = [loc for loc, _ in find_known_locations(message)]
            if not asked_locs and "ở đâu" not in low:
                m_loc = re.search(
                    r"(?i:(?:còn|sống)?\s*ở\s+)([^\s?.,!]+(?:\s+[^\s?.,!]+){0,2})",
                    message,
                )
                if m_loc:
                    cand = m_loc.group(1).strip(" ?.,!")
                    cand = re.split(r"\s+(?:không|phải|vậy|nhỉ)\b", cand, maxsplit=1, flags=re.IGNORECASE)[0].strip()
                    if cand and cand[0].isupper():
                        asked_locs = [cand]
            if len(asked_locs) == 1 and "ở đâu" not in low and ("?" in message or "có sống ở" in low or "còn ở" in low):
                if asked_locs[0].casefold() == val.casefold():
                    parts.append(f"Đúng vậy, hiện tại bạn đang ở {val}.")
                else:
                    parts.append(f"Không, nơi ở hiện tại của bạn là {val}.")
            else:
                parts.append(f"Nơi ở hiện tại của bạn là {val}.")
        elif key == "profession":
            parts.append(f"Nghề nghiệp hiện tại của bạn là {val}.")
        elif key == "response_style":
            parts.append(f"Style trả lời bạn thích là: {val}.")
        elif key == "interests":
            parts.append(f"Mối quan tâm chính của bạn là: {val}.")
        elif key == "favorite_drink":
            parts.append(f"Đồ uống yêu thích của bạn là {val}.")
        elif key == "favorite_food":
            parts.append(f"Món ăn yêu thích của bạn là {val}.")
        elif key == "pet":
            parts.append(f"Bạn đang nuôi {val}.")

    if not parts:
        q_tokens = {
            tok
            for tok in re.findall(r"[\wÀ-ỹ-]+", low)
            if len(tok) >= 3 and tok not in {"mình", "của", "bạn", "hiện", "tại", "đang", "như", "thế", "nào", "không", "nhắc", "lại"}
        }
        candidates: list[str] = []
        if summary:
            candidates.extend(line[2:].strip() for line in summary.splitlines() if line.strip().startswith("- "))
        for msg in recent_messages or []:
            if msg.get("role") == "user" and msg.get("content") != message:
                candidates.append(_condense_text(str(msg.get("content", "")), max_chars=160))
        best_line = ""
        best_score = 0
        for cand in candidates:
            cand_low = cand.casefold()
            overlap = sum(1 for tok in q_tokens if tok in cand_low)
            if overlap > best_score:
                best_score = overlap
                best_line = cand
        if best_line and best_score >= 2:
            return f"Theo ngữ cảnh phiên hiện tại: {best_line}"
        return "Mình chưa có thông tin về điều này trong ngữ cảnh hiện tại."

    style = facts.get("response_style", "").casefold()
    if "bullet" in style and len(parts) > 1:
        bullets = parts[:3]
        if len(parts) > 3:
            bullets[2] = bullets[2] + " " + " ".join(parts[3:])
        return "\n".join(f"- {item}" for item in bullets)
    return " ".join(parts)
