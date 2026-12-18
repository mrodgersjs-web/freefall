"""OpenAI-compatible Chat Completions streaming: Ollama, LM Studio, vLLM, any
server that speaks /v1/chat/completions. OpenRouter subclasses this."""

from __future__ import annotations

from typing import AsyncIterator, Sequence
from urllib.parse import urlsplit

from ..commands import model_space
from ..config import _is_direct_lan, _is_loopback
from ..redact import redact_provider_text
from ._http import client, sse_json
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec

OLLAMA_PORT = 11434
# Thinking off on Ollama / local Qwen servers. /v1/chat/completions reads
# `reasoning_effort` ("none" turns thinking off; GPT-OSS maps it to "low"),
# native /api/chat reads `think`, and vLLM/SGLang Qwen3.8/4 reads
# `chat_template_kwargs.enable_thinking`. Unknown fields are ignored.
OLLAMA_THINK_OFF = {
    "reasoning_effort": "none",
    "think": False,
    "chat_template_kwargs": {"enable_thinking": False},
}


def _format_user_parts(text: str, images: Sequence[Frame], *, prefix_len: int = 0) -> str | list[dict]:
    if not images:
        return text
    img_parts: list[dict] = [{"type": "image_url", "image_url": {"url": f.data_url()}} for f in images]
    if prefix_len > 0 and text:
        # Place the immutable static prefix BEFORE the changing image and the
        # per-turn dynamic tail AFTER it so KV prefix caches hit left-to-right.
        prefix = text[:prefix_len].rstrip("\n")
        tail = text[prefix_len:].lstrip("\n")
        parts: list[dict] = []
        if prefix:
            parts.append({"type": "text", "text": prefix})
        parts.extend(img_parts)
        if tail:
            parts.append({"type": "text", "text": tail})
        return parts
    parts = list(img_parts)
    if text:
        parts.append({"type": "text", "text": text})
    return parts


def build_payload(model: str, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
    out: list[dict] = []
    for m in messages:
        msg_images = getattr(m, "images", ()) or ()
        msg_prefix_len = getattr(m, "prefix_len", 0) or 0
        if msg_images and m.role == "user":
            content: str | list[dict] = _format_user_parts(m.content, msg_images, prefix_len=msg_prefix_len)
        else:
            content = m.content
        out.append({"role": m.role, "content": content})
    if images:
        if not out or out[-1]["role"] != "user":
            out.append({"role": "user", "content": _format_user_parts("", images)})
        else:
            last_msg = messages[-1] if messages and messages[-1].role == "user" else None
            prefix_len = (getattr(last_msg, "prefix_len", 0) or 0) if last_msg is not None else 0
            existing = out[-1]["content"]
            if isinstance(existing, list):
                out[-1]["content"] = existing + [
                    {"type": "image_url", "image_url": {"url": f.data_url()}} for f in images
                ]
            else:
                out[-1]["content"] = _format_user_parts(existing, images, prefix_len=prefix_len)
    return {
        "model": model,
        "messages": out,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream_options": {"include_usage": True},
    }


class OpenAICompatibleProvider:
    supports_images = True
    supports_audio_in = False
    vendor = "openai-compatible"

    def __init__(
        self,
        model: str,
        api_key: str | None,
        base_url: str,
        vendor: str | None = None,
        think_off: bool = False,
        reasoning_effort: str = "",
        fallback_base_urls: Sequence[str] = (),
    ):
        if vendor:
            self.vendor = vendor
        # Ollama thinking models spend seconds thinking before the first
        # command line; off unless config keeps it on (is_ollama, create).
        self.think_off = think_off
        # Config reasoning_effort, only from create() below: the OpenRouter,
        # DeepSeek and Vercel subclasses build their own and never send it.
        self.reasoning_effort = reasoning_effort.strip()
        self.model = model
        self.name = f"{self.vendor}:{model}"
        self._key = api_key
        self.base_url = base_url
        self.fallback_base_urls = tuple(u.rstrip("/") for u in fallback_base_urls if u and u.rstrip("/") != base_url.rstrip("/"))
        self.last_used_url = base_url
        self.failovers = 0
        self.timing = StreamTiming()
        self.coordinate_space = model_space(model)
        try:
            host = urlsplit(base_url).hostname if base_url else None
        except ValueError:
            host = None
        self._is_lan = bool(host and _is_direct_lan(host))
        # Direct LAN / WireGuard inference servers (Blackwell Basalt / vLLM)
        # support prompt KV-prefix anchoring across turns.
        self.supports_kv_anchor = self._is_lan and self.vendor in ("openai-compatible", "vllm", "ollama")

    def headers(self) -> dict[str, str]:
        h = {"content-type": "application/json"}
        if self._key:
            h["authorization"] = f"Bearer {self._key}"
        return h

    async def warm(self, *, include_fallbacks: bool = True) -> None:
        """Pre-open keep-alive TCP sockets for direct LAN/WireGuard primary and fallback lanes."""
        urls = [self.base_url, *(self.fallback_base_urls if include_fallbacks else ())]
        headers = self.headers()
        for url in urls:
            if not url:
                continue
            try:
                host = urlsplit(url).hostname
            except ValueError:
                continue
            if not _is_direct_lan(host):
                continue
            try:
                await client(url).get(
                    f"{url.rstrip('/')}/models",
                    headers=headers,
                    timeout=2.0,
                )
            except Exception:
                # Best-effort keep-alive prefetch; never fail session startup.
                continue

    def payload(self, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
        p = build_payload(self.model, messages, images, max_tokens)
        if self.think_off:
            p.update(OLLAMA_THINK_OFF)
        elif self.reasoning_effort:
            p["reasoning_effort"] = self.reasoning_effort
            if self._is_lan and self.reasoning_effort.lower() == "none":
                p["chat_template_kwargs"] = {"enable_thinking": False}
        if self._is_lan:
            p["cache_prompt"] = True
        return p

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        if not self.base_url:
            raise ProviderError(f"no base URL for {self.vendor}")
        urls = (self.base_url, *self.fallback_base_urls)
        payload = self.payload(messages, images, max_tokens)
        headers = self.headers()
        last_exc: Exception | None = None
        for idx, url in enumerate(urls):
            self.timing = StreamTiming()
            yielded = False
            try:
                async for ev in sse_json(
                    f"{url}/chat/completions",
                    headers=headers,
                    payload=payload,
                    timing=self.timing,
                    base_url=url,
                    model_spec=self.name,
                ):
                    if "error" in ev:
                        err = ev["error"]
                        msg = err.get("message", "") if isinstance(err, dict) else str(err)
                        raise ProviderError(f"{self.vendor} error: {redact_provider_text(msg)[:200]}")
                    for choice in ev.get("choices") or []:
                        text = (choice.get("delta") or {}).get("content")
                        if text:
                            self.timing.mark_token()
                            yielded = True
                            # Flush newline-terminated command lines immediately so
                            # line 1 parses & dispatches while later tokens stream.
                            if "\n" in text:
                                self.timing.mark_first_line()
                                parts = text.splitlines(keepends=True)
                                for part in parts:
                                    if part:
                                        yield part
                            else:
                                yield text
                        if choice.get("finish_reason") == "length":
                            self.timing.truncated = True
                    usage = ev.get("usage")
                    if usage:
                        self.timing.input_tokens = usage.get("prompt_tokens")
                        self.timing.output_tokens = usage.get("completion_tokens")
                        details = usage.get("prompt_tokens_details") or {}
                        if isinstance(details, dict) and details.get("cached_tokens") is not None:
                            self.timing.cached_tokens = int(details["cached_tokens"])
                    timings = ev.get("timings")
                    if isinstance(timings, dict) and self.timing.cached_tokens is None and timings.get("cache_n") is not None:
                        self.timing.cached_tokens = int(timings["cache_n"])
                self.last_used_url = url
                self.timing.mark_done()
                return
            except Exception as exc:
                last_exc = exc
                # Fail over to the next lane only before any token was emitted.
                if yielded or idx + 1 >= len(urls):
                    raise
                self.failovers += 1
        if last_exc is not None:
            raise last_exc

    async def stream_lines(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        """Yield each complete non-empty line immediately as SSE chunks arrive."""
        buf = ""
        async for chunk in self.stream(messages, images=images, tools=tools, max_tokens=max_tokens):
            buf += chunk
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                stripped = line.strip()
                if stripped:
                    yield stripped
        tail = buf.strip()
        if tail:
            yield tail


def is_ollama(vendor: str, base_url: str) -> bool:
    """The `ollama:` spec, or any compatible spec at Ollama's port on this Mac."""
    if vendor == "ollama":
        return True
    try:
        parts = urlsplit(base_url)
        return parts.port == OLLAMA_PORT and _is_loopback(parts.hostname)
    except ValueError:
        return False


def create(model: str, config, vendor: str = "openai-compatible") -> OpenAICompatibleProvider:
    key_vendor = vendor if vendor in config.key_envs else "openai-compatible"
    base_url = config.base_url(vendor)
    think_off = is_ollama(vendor, base_url) and not config.ollama_think(model)
    return OpenAICompatibleProvider(
        model,
        config.api_key(key_vendor),
        base_url,
        vendor=vendor,
        think_off=think_off,
        reasoning_effort=config.reasoning_effort,
        fallback_base_urls=config.fallback_urls(vendor),
    )
