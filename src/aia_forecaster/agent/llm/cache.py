from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from aia_forecaster.agent.llm.base import ChatMessage


@dataclass(frozen=True)
class LLMCacheKey:
    provider: str
    model: str
    temperature: float
    max_tokens: int
    json_mode: bool
    messages: list[ChatMessage]

    def digest(self) -> str:
        payload = {
            "provider": self.provider,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "json_mode": self.json_mode,
            "messages": [{"role": m.role, "content": m.content} for m in self.messages],
        }
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


class FileLLMCache:
    def __init__(self, root_dir: str) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)

    def get(self, key: LLMCacheKey) -> str | None:
        path = self._root / f"{key.digest()}.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return str(data["text"])

    def put(self, key: LLMCacheKey, text: str) -> None:
        path = self._root / f"{key.digest()}.json"
        path.write_text(json.dumps({"text": text}, ensure_ascii=True), encoding="utf-8")
