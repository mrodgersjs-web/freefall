"""Written plain-English routines stored locally in `~/.freefall/routines.json` (#1896).

Unlike recorded step-replay routines (`tasks/routines.py`), a written routine
saves a named plain-English prompt once so repeat workflows ("check my draft",
"triage inbox", "summarize PR") can be triggered by exact name from the CLI or
Live voice and completed in 1-2 turns.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .redact import MARK, redact, redact_provider_text

DEFAULT_ROUTINES_PATH = Path.home() / ".freefall" / "routines.json"
MAX_WRITTEN_ROUTINES = 64
MAX_NAME_CHARS = 80
MAX_INSTRUCTIONS_CHARS = 2000
VALID_MODES = frozenset({"review", "act"})

_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_TRIGGER_PREFIX_RE = re.compile(r"^(?:please\s+)?(?:run|start|execute)\s+(?:the\s+)?(?:routine\s+)?", re.I)
_TRAILING_PUNCT = " \t\r\n.!?,;:"


class WrittenRoutineError(ValueError):
    """Raised when a written routine name, payload, placeholder, or file is invalid."""


def normalize_routine_name(name: str) -> str:
    """Collapse internal whitespace and lowercase for exact case-insensitive lookup."""
    return " ".join(str(name or "").strip().split()).lower()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _contains_secret(text: str) -> bool:
    """Refuse to persist strings containing credentials, tokens, or URL secrets."""
    if not text:
        return False
    if MARK in text:
        return True
    return redact(text) != text or redact_provider_text(text) != text


def _validate_name(name: str) -> str:
    cleaned = " ".join(str(name or "").strip().split())
    if not cleaned or not any(ch.isalnum() for ch in cleaned):
        raise WrittenRoutineError("routine name must contain at least one letter or digit")
    if len(cleaned) > MAX_NAME_CHARS:
        raise WrittenRoutineError(f"routine name is {len(cleaned)} characters; at most {MAX_NAME_CHARS}")
    if any(ord(ch) < 32 for ch in cleaned):
        raise WrittenRoutineError("routine name must be printable single-line text")
    if _contains_secret(cleaned):
        raise WrittenRoutineError("routine name looks like it contains a secret and cannot be saved")
    return cleaned


def _validate_instructions(instructions: str) -> str:
    cleaned = str(instructions or "").strip()
    if not cleaned:
        raise WrittenRoutineError("routine instructions cannot be empty")
    if len(cleaned) > MAX_INSTRUCTIONS_CHARS:
        raise WrittenRoutineError(
            f"routine instructions are {len(cleaned)} characters; at most {MAX_INSTRUCTIONS_CHARS}"
        )
    if any(ord(ch) < 32 and ch not in ("\n", "\t") for ch in cleaned):
        raise WrittenRoutineError("routine instructions contain unsupported control characters")
    if _contains_secret(cleaned):
        raise WrittenRoutineError("routine instructions look like they contain a secret and cannot be saved")
    return cleaned


def _validate_mode(mode: str) -> str:
    m = str(mode or "review").strip().lower()
    if m not in VALID_MODES:
        raise WrittenRoutineError(f"routine mode must be one of {sorted(VALID_MODES)}, got {mode!r}")
    return m


def _validate_app(app: str) -> str:
    cleaned = " ".join(str(app or "").strip().split())
    if len(cleaned) > 120:
        raise WrittenRoutineError("routine app name is too long (max 120 characters)")
    if any(ord(ch) < 32 for ch in cleaned):
        raise WrittenRoutineError("routine app name must be printable text")
    return cleaned


@dataclass(frozen=True)
class WrittenRoutine:
    name: str
    instructions: str
    mode: str = "review"
    app: str = ""
    created_at: str = ""
    updated_at: str = ""

    @property
    def key(self) -> str:
        return normalize_routine_name(self.name)

    def placeholders(self) -> list[str]:
        seen: list[str] = []
        for match in _PLACEHOLDER_RE.finditer(self.instructions):
            var = match.group(1)
            if var not in seen:
                seen.append(var)
        return seen

    def render(self, values: dict[str, str] | None = None) -> str:
        """Substitute `{slot}` blanks cleanly without executing Python format specs."""
        needed = self.placeholders()
        provided = {str(k).strip(): str(v).strip() for k, v in (values or {}).items() if str(k).strip()}
        missing = [k for k in needed if not provided.get(k)]
        if missing:
            raise WrittenRoutineError(
                f"routine {self.name!r} requires value(s) for: {', '.join(missing)}"
            )
        if not needed:
            return self.instructions
        return _PLACEHOLDER_RE.sub(lambda m: provided[m.group(1)], self.instructions)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WrittenRoutine:
        if not isinstance(data, dict):
            raise WrittenRoutineError("routine entry must be a JSON object")
        name = _validate_name(data.get("name", ""))
        instructions = _validate_instructions(data.get("instructions", ""))
        mode = _validate_mode(data.get("mode", "review"))
        app = _validate_app(data.get("app", ""))
        now = _now_iso()
        return cls(
            name=name,
            instructions=instructions,
            mode=mode,
            app=app,
            created_at=str(data.get("created_at") or now),
            updated_at=str(data.get("updated_at") or now),
        )


def build_routine_prompt(routine: WrittenRoutine, values: dict[str, str] | None = None) -> str:
    """Render a compact planner/Guide prompt so saved routines finish in 1-2 turns."""
    body = routine.render(values)
    parts = [f"Saved routine ({routine.name}):"]
    if routine.app:
        parts.append(f"Target app: {routine.app}.")
    if routine.mode == "review":
        parts.append("Review only: inspect the screen, report findings and point; do not click or type.")
    parts.append(body)
    return " ".join(parts)


def parse_var_pairs(pairs: list[str] | tuple[str, ...] | None) -> dict[str, str]:
    """Parse CLI `--var key=value` arguments into a dict."""
    out: dict[str, str] = {}
    for raw in pairs or ():
        key, sep, val = str(raw).partition("=")
        key = key.strip()
        if not sep or not key:
            raise WrittenRoutineError(f"--var expects NAME=VALUE, got {raw!r}")
        out[key] = val.strip()
    return out


class RoutineStore:
    """Local JSON CRUD store for written routines (`~/.freefall/routines.json`)."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path).expanduser() if path is not None else DEFAULT_ROUTINES_PATH

    @classmethod
    def in_data_dir(cls, data_dir: str | Path) -> RoutineStore:
        return cls(Path(data_dir).expanduser() / "routines.json")

    def load(self) -> dict[str, WrittenRoutine]:
        if not self.path.exists():
            return {}
        try:
            raw = self.path.read_text(encoding="utf-8")
        except OSError as exc:
            raise WrittenRoutineError(f"cannot read routines file {self.path}: {exc}") from exc
        if not raw.strip():
            return {}
        try:
            payload = json.loads(raw)
        except ValueError as exc:
            raise WrittenRoutineError(f"routines file {self.path} is not valid JSON: {exc}") from None
        rows = payload.get("routines") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            raise WrittenRoutineError(f"routines file {self.path} must contain a 'routines' list")
        out: dict[str, WrittenRoutine] = {}
        for row in rows:
            r = WrittenRoutine.from_dict(row)
            out[r.key] = r
        return out

    def _write(self, items: dict[str, WrittenRoutine]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ordered = [r.to_dict() for r in sorted(items.values(), key=lambda item: item.key)]
        data = {"version": 1, "routines": ordered}
        tmp = tempfile.NamedTemporaryFile("w", dir=self.path.parent, encoding="utf-8", delete=False)
        try:
            with tmp:
                json.dump(data, tmp, indent=2, ensure_ascii=False)
                tmp.write("\n")
            try:
                os.chmod(tmp.name, 0o600)
            except OSError:
                pass
            os.replace(tmp.name, self.path)
        except OSError as exc:
            Path(tmp.name).unlink(missing_ok=True)
            raise WrittenRoutineError(f"cannot write routines file {self.path}: {exc}") from exc

    def list(self) -> list[WrittenRoutine]:
        return sorted(self.load().values(), key=lambda item: item.key)

    def get(self, name: str) -> WrittenRoutine | None:
        key = normalize_routine_name(name)
        if not key:
            return None
        return self.load().get(key)

    def save(
        self,
        name: str,
        instructions: str,
        *,
        mode: str = "review",
        app: str = "",
    ) -> WrittenRoutine:
        clean_name = _validate_name(name)
        clean_inst = _validate_instructions(instructions)
        clean_mode = _validate_mode(mode)
        clean_app = _validate_app(app)
        items = self.load()
        key = normalize_routine_name(clean_name)
        existing = items.get(key)
        if existing is None and len(items) >= MAX_WRITTEN_ROUTINES:
            raise WrittenRoutineError(f"at most {MAX_WRITTEN_ROUTINES} routines can be saved")
        now = _now_iso()
        routine = WrittenRoutine(
            name=clean_name,
            instructions=clean_inst,
            mode=clean_mode,
            app=clean_app,
            created_at=existing.created_at if existing else now,
            updated_at=now,
        )
        items[key] = routine
        self._write(items)
        return routine

    def remove(self, name: str) -> bool:
        key = normalize_routine_name(name)
        if not key:
            return False
        items = self.load()
        if key not in items:
            return False
        del items[key]
        self._write(items)
        return True

    def clear(self) -> None:
        self._write({})

    def match_voice(self, transcript: str) -> tuple[WrittenRoutine, dict[str, str]] | None:
        """Match a final Live voice utterance to an exact saved routine name.

        Accepts exact `"<name>"`, `"run <name>"`, or `"run routine <name>"`
        (case-insensitive, ignoring trailing punctuation). When a routine has
        exactly one `{slot}` placeholder, also accepts `"run <name> for <val>"`
        or `"run <name> with <slot>=<val>"`. Unrelated speech never triggers.
        """
        text = " ".join(str(transcript or "").strip().split()).strip(_TRAILING_PUNCT)
        if not text:
            return None
        items = self.load()
        if not items:
            return None

        candidates = [text]
        stripped = _TRIGGER_PREFIX_RE.sub("", text).strip(_TRAILING_PUNCT)
        if stripped and stripped != text:
            candidates.insert(0, stripped)

        # 1. Exact name match (highest priority).
        for cand in candidates:
            key = normalize_routine_name(cand)
            if key in items:
                return items[key], {}

        # 2. Exact name followed by `with k=v` or `for <value>` for single-blank routines.
        for cand in candidates:
            low = cand.lower()
            for key, routine in sorted(items.items(), key=lambda kv: len(kv[0]), reverse=True):
                if not low.startswith(key + " "):
                    continue
                rest = cand[len(key) :].strip(_TRAILING_PUNCT)
                if not rest:
                    return routine, {}
                if rest.lower().startswith("with "):
                    tail = rest[5:].strip()
                    vals: dict[str, str] = {}
                    ok = True
                    for token in re.split(r"\s+and\s+|,\s*", tail):
                        k, sep, v = token.partition("=")
                        if not sep or not k.strip() or not v.strip():
                            ok = False
                            break
                        vals[k.strip()] = v.strip()
                    if ok and vals:
                        return routine, vals
                slots = routine.placeholders()
                if len(slots) == 1 and rest.lower().startswith("for "):
                    val = rest[4:].strip(_TRAILING_PUNCT)
                    if val:
                        return routine, {slots[0]: val}
        return None
