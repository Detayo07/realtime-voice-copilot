from __future__ import annotations

import re

CLAUSE_BOUNDARY_RE = re.compile(r"([.!?]+(?:\s+|$)|[:;\n]+(?:\s+|$)|,\s+)")


class ClauseChunker:
    """Flushes speakable clauses from a token stream for low Time-to-First-Audio."""

    def __init__(self, min_clause_chars: int = 24) -> None:
        self.min_clause_chars = min_clause_chars
        self._buffer = ""

    def push(self, token: str) -> list[str]:
        if not token:
            return []
        self._buffer += token
        emitted: list[str] = []

        while True:
            flush_end: int | None = None
            for match in CLAUSE_BOUNDARY_RE.finditer(self._buffer):
                end_idx = match.end()
                candidate = self._buffer[:end_idx].strip()
                is_sentence_end = any(ch in match.group(0) for ch in ".!?\n")
                if len(candidate) >= self.min_clause_chars or (
                    is_sentence_end and len(candidate) >= 6
                ):
                    flush_end = end_idx
                    break
            if flush_end is None:
                break
            emitted.append(self._buffer[:flush_end].strip())
            self._buffer = self._buffer[flush_end:]

        return emitted

    def flush(self) -> str | None:
        rem = self._buffer.strip()
        self._buffer = ""
        return rem if rem else None
