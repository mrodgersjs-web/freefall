"""Privacy-safe bounded LRU selector memory for Tier-0 JEV clicks (<5ms).

Maps `(app_or_domain, target_phrase)` -> `(role, label, hint)` ONLY.
Never stores typed values, user text, URL query parameters, tokens, cookies,
passwords, or password-field anchors.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..redact import MARK, redact, redact_provider_text

DEFAULT_MEMORY_PATH = Path.home() / ".freefall" / "jev_selectors.json"
DEFAULT_MAX_ENTRIES = 256
MAX_LABEL_CHARS = 120
MAX_HINT_CHARS = 160
MAX_PHRASE_CHARS = 120

_LEAD_STOP = frozenset({"the", "a", "an", "click", "press", "tap", "hit", "open", "select"})
_SENSITIVE_ROLES = frozenset({"axsecuretextfield", "password", "securetextfield"})
_SENSITIVE_WORDS = re.compile(
    r"\b(?:password|passcode|passwd|secret|api[_ -]?key|access[_ -]?token|auth[_ -]?token|"
    r"otp|2fa|cvv|cvc|ssn|social\s+security|credit\s+card|card\s+number|pin\s*code)\b",
    re.I,
)


def normalize_scope(app_or_url: str) -> str:
    """Normalize an app name or URL strictly to a domain/app key (no paths, queries, or creds)."""
    raw = str(app_or_url or "").strip()
    if not raw:
        return ""
    if "://" in raw:
        try:
            parts = urlsplit(raw)
            host = (parts.hostname or "").strip().lower()
            if host:
                return host
        except ValueError:
            return ""
    # Strip any accidental query/path fragment if someone passed host/path.
    if "/" in raw and " " not in raw:
        try:
            host = (urlsplit(f"https://{raw}").hostname or "").strip().lower()
            if host:
                return host
        except ValueError:
            pass
    return " ".join(raw.split()).lower()[:120]


def normalize_phrase(phrase: str) -> str:
    """Normalize a spoken/written target phrase for consistent Tier-0 cache lookup."""
    tokens = re.findall(r"[a-z0-9]+", str(phrase or "").lower())
    while tokens and tokens[0] in _LEAD_STOP and len(tokens) > 1:
        tokens.pop(0)
    return " ".join(tokens)[:MAX_PHRASE_CHARS]


def _is_sensitive_text(text: str) -> bool:
    if not text:
        return False
    if MARK in text:
        return True
    if redact(text) != text or redact_provider_text(text) != text:
        return True
    if _SENSITIVE_WORDS.search(text):
        return True
    return False


def _is_sensitive_role(role: str) -> bool:
    return str(role or "").strip().lower() in _SENSITIVE_ROLES


def _clean_field(value: str, limit: int) -> str:
    return " ".join(str(value or "").strip().split())[:limit]


@dataclass(frozen=True)
class SelectorAnchor:
    """Structural UI anchor ONLY: never stores typed values, coordinates, or secrets."""

    role: str
    label: str
    hint: str = ""
    hits: int = 1
    updated_t: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "label": self.label,
            "hint": self.hint,
            "hits": self.hits,
            "updated_t": self.updated_t,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SelectorAnchor | None:
        if not isinstance(data, dict):
            return None
        role = _clean_field(data.get("role", ""), 64)
        label = _clean_field(data.get("label", ""), MAX_LABEL_CHARS)
        hint = _clean_field(data.get("hint", ""), MAX_HINT_CHARS)
        if not role and not label and not hint:
            return None
        if _is_sensitive_role(role) or _is_sensitive_text(label) or _is_sensitive_text(hint):
            return None
        return cls(
            role=role,
            label=label,
            hint=hint,
            hits=max(1, int(data.get("hits", 1) or 1)),
            updated_t=float(data.get("updated_t", 0.0) or 0.0),
        )


def build_anchor_hint(candidate: dict[str, Any] | None = None, *, handle: Any = None) -> tuple[str, str, str]:
    """Extract strictly structural `(role, label, aria/dom_hint)` from a verified candidate/handle.

    Never reads `.value` or typed user content.
    """
    role = ""
    label = ""
    hint = ""
    if handle is not None:
        role = _clean_field(getattr(handle, "role", "") or "", 64)
        label = _clean_field(getattr(handle, "label", "") or "", MAX_LABEL_CHARS)
        dom_id = _clean_field(str(getattr(handle, "dom_id", "") or ""), 80)
        aria = _clean_field(str(getattr(handle, "aria", "") or ""), 120)
        if aria:
            hint = f"aria:{aria}"
        elif dom_id:
            hint = f"dom:{role or 'el'}#{dom_id}"
        elif role and label:
            hint = f"role={role}[name={label}]"
    if isinstance(candidate, dict):
        if not role:
            role = _clean_field(str(candidate.get("role") or ""), 64)
        if not label:
            for key in ("title", "label", "placeholder"):
                if candidate.get(key):
                    label = _clean_field(str(candidate[key]), MAX_LABEL_CHARS)
                    break
        if not hint:
            cid = _clean_field(str(candidate.get("id") or ""), 80)
            if cid:
                hint = f"dom:{role or 'el'}#{cid}"
            elif role and label:
                hint = f"role={role}[name={label}]"
            elif role:
                hint = f"ax:{role}"
    return role, label, hint[:MAX_HINT_CHARS]


class JevSelectorMemory:
    """Bounded LRU cache mapping `(app_or_domain, target_phrase) -> SelectorAnchor`."""

    def __init__(self, *, max_entries: int = DEFAULT_MAX_ENTRIES, path: Path | str | None = None) -> None:
        self.max_entries = max(1, int(max_entries))
        self.path = Path(path).expanduser() if path is not None else None
        self._entries: OrderedDict[tuple[str, str], SelectorAnchor] = OrderedDict()
        self.stats = {"hits": 0, "misses": 0, "writes": 0, "evictions": 0, "rejected": 0}
        if self.path is not None and self.path.exists():
            self.load()

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, app_or_domain: str, target_phrase: str) -> SelectorAnchor | None:
        key = (normalize_scope(app_or_domain), normalize_phrase(target_phrase))
        if not key[0] or not key[1]:
            self.stats["misses"] += 1
            return None
        anchor = self._entries.get(key)
        if anchor is None:
            self.stats["misses"] += 1
            return None
        self._entries.move_to_end(key)
        self.stats["hits"] += 1
        return anchor

    def remember(
        self,
        app_or_domain: str,
        target_phrase: str,
        *,
        role: str,
        label: str,
        hint: str = "",
    ) -> SelectorAnchor | None:
        scope = normalize_scope(app_or_domain)
        phrase = normalize_phrase(target_phrase)
        clean_role = _clean_field(role, 64)
        clean_label = _clean_field(label, MAX_LABEL_CHARS)
        clean_hint = _clean_field(hint, MAX_HINT_CHARS)

        if not scope or not phrase or (not clean_label and not clean_hint):
            self.stats["rejected"] += 1
            return None
        if (
            _is_sensitive_role(clean_role)
            or _is_sensitive_text(phrase)
            or _is_sensitive_text(clean_label)
            or _is_sensitive_text(clean_hint)
        ):
            self.stats["rejected"] += 1
            return None

        key = (scope, phrase)
        prev = self._entries.get(key)
        hits = (prev.hits + 1) if prev is not None else 1
        anchor = SelectorAnchor(
            role=clean_role,
            label=clean_label,
            hint=clean_hint,
            hits=hits,
            updated_t=round(time.time(), 3),
        )
        self._entries[key] = anchor
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
            self.stats["evictions"] += 1
        self.stats["writes"] += 1
        if self.path is not None:
            self.save()
        return anchor

    def invalidate(self, app_or_domain: str, target_phrase: str) -> bool:
        key = (normalize_scope(app_or_domain), normalize_phrase(target_phrase))
        removed = self._entries.pop(key, None) is not None
        if removed and self.path is not None:
            self.save()
        return removed

    def clear(self) -> None:
        self._entries.clear()
        if self.path is not None:
            self.save()

    @staticmethod
    def match_candidates(anchor: SelectorAnchor, candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Deterministically match a cached `(role, label, hint)` anchor against live candidates (<1ms)."""
        if not candidates:
            return None
        want_role = anchor.role.lower()
        want_label = anchor.label.lower()
        dom_id = ""
        if anchor.hint.startswith("dom:") and "#" in anchor.hint:
            dom_id = anchor.hint.split("#", 1)[1].strip().lower()

        best: tuple[int, int, int, dict[str, Any]] | None = None
        for c in candidates:
            if c.get("w", 1) <= 0 or c.get("h", 1) <= 0:
                continue
            c_role = str(c.get("role") or "").strip().lower()
            c_id = str(c.get("id") or "").strip().lower()
            c_labels = [
                str(c.get(k) or "").strip().lower()
                for k in ("title", "label", "placeholder")
                if c.get(k)
            ]
            score = 0
            if dom_id and c_id and c_id == dom_id:
                score += 6
            if want_label and any(lbl == want_label for lbl in c_labels):
                score += 4
            elif want_label and any(want_label in lbl or lbl in want_label for lbl in c_labels if lbl):
                score += 2
            if want_role and c_role:
                if c_role == want_role or want_role.lstrip("ax") == c_role.lstrip("ax"):
                    score += 3
                else:
                    continue
            if score < 4:
                continue
            rank = (score, 1 if c.get("source") in ("cdp_dom", "browser_harness") else 0, -int(c.get("y", 0)))
            if best is None or rank > best[:3]:
                best = (*rank, c)
        return best[3] if best is not None else None

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {"scope": scope, "phrase": phrase, **anchor.to_dict()}
            for (scope, phrase), anchor in self._entries.items()
        ]
        tmp = tempfile.NamedTemporaryFile("w", dir=self.path.parent, encoding="utf-8", delete=False)
        try:
            with tmp:
                json.dump({"version": 1, "max_entries": self.max_entries, "entries": rows}, tmp, indent=2)
                tmp.write("\n")
            try:
                os.chmod(tmp.name, 0o600)
            except OSError:
                pass
            os.replace(tmp.name, self.path)
        except OSError:
            Path(tmp.name).unlink(missing_ok=True)

    def load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        rows = data.get("entries") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            return
        self._entries.clear()
        for row in rows[-self.max_entries :]:
            if not isinstance(row, dict):
                continue
            scope = normalize_scope(row.get("scope", ""))
            phrase = normalize_phrase(row.get("phrase", ""))
            anchor = SelectorAnchor.from_dict(row)
            if scope and phrase and anchor is not None and not _is_sensitive_text(phrase):
                self._entries[(scope, phrase)] = anchor
