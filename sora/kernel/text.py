"""Streaming filters for emotion tags and inline reasoning blocks."""
import re
from typing import List, Tuple

OPEN, CLOSE = "<think>", "</think>"
TAG_OPEN, TAG_CLOSE = "【", "】"
TAG_LIMIT = 16
EMOTION_TAGS = ("neutral", "happy2", "curious1", "thinking", "teasing", "surprised", "sad", "annoyed")
# Small models sometimes write a tag in ASCII brackets, or echo the marker added to cut-off history.
SQUARE = {f"[{tag}]": tag for tag in EMOTION_TAGS} | {"[interrupted]": ""}

Segment = Tuple[str, str]  # ("text" | "think" | "tag", value)


def _held_suffix(buf: str, markers: Tuple[str, ...]) -> int:
    """Length of the longest buffer suffix that could still become a marker."""
    for n in range(min(len(buf), max(map(len, markers)) - 1), 0, -1):
        if any(m.startswith(buf[-n:]) for m in markers):
            return n
    return 0


class StreamFilter:
    """Splits a token stream into text, reasoning and tags, holding back partial markers."""

    def __init__(self, tags: bool = True):
        self.tags = tags
        self.reset()

    def reset(self) -> None:
        self._buf = ""
        self._thinking = False
        self._last = ""        # last text character emitted
        self._removed = True   # a marker was just removed (or nothing emitted yet)

    def _text(self, out: List[Segment], text: str) -> None:
        if self.tags and text:
            text = text.replace(TAG_CLOSE, "")
        if self._removed and text:
            # Avoid the doubled space (or leading blank) left behind by a removed marker.
            if not self._last:
                text = text.lstrip()
            elif self._last.isspace() and text[0] == " ":
                text = text[1:]
        if text:
            self._last, self._removed = text[-1], False
            out.append(("text", text))

    def feed(self, delta: str) -> List[Segment]:
        self._buf += delta
        out: List[Segment] = []
        while self._buf:
            if self._thinking:
                end = self._buf.find(CLOSE)
                if end < 0:
                    keep = _held_suffix(self._buf, (CLOSE,))
                    chunk = self._buf[: len(self._buf) - keep]
                    self._buf = self._buf[len(chunk):]
                    if chunk:
                        out.append(("think", chunk))
                    break
                if end:
                    out.append(("think", self._buf[:end]))
                self._buf = self._buf[end + len(CLOSE):]
                self._thinking, self._removed = False, True
                continue

            literals = (OPEN, CLOSE) + (tuple(SQUARE) if self.tags else ())
            markers = literals + ((TAG_OPEN,) if self.tags else ())
            found = [(i, m) for m in markers if (i := self._buf.find(m)) >= 0]
            if not found:
                keep = _held_suffix(self._buf, literals)
                cut = len(self._buf) - keep
                self._text(out, self._buf[:cut])
                self._buf = self._buf[cut:]
                break

            index, marker = min(found)
            self._text(out, self._buf[:index])
            self._buf = self._buf[index:]
            if marker in SQUARE:
                self._buf = self._buf[len(marker):]
                self._removed = True
                if SQUARE[marker]:
                    out.append(("tag", SQUARE[marker]))
                continue
            if marker != TAG_OPEN:
                self._buf = self._buf[len(marker):]
                self._thinking, self._removed = marker == OPEN, True
                continue

            close, newline = self._buf.find(TAG_CLOSE), self._buf.find("\n")
            if 0 < close <= TAG_LIMIT and not 0 < newline < close:
                out.append(("tag", self._buf[1:close].strip()))
                self._buf = self._buf[close + 1:]
                self._removed = True
            elif 0 < newline <= TAG_LIMIT:
                self._buf = self._buf[newline:]      # broken tag: drop the fragment
            elif len(self._buf) > TAG_LIMIT:
                self._buf = self._buf[1:]            # not a tag: release without delimiter
            else:
                break                                # wait for more input
        return out

    def flush(self) -> List[Segment]:
        out: List[Segment] = []
        if self._thinking:
            if self._buf:
                out.append(("think", self._buf))
        elif not (self.tags and self._buf.startswith(TAG_OPEN)):
            self._text(out, self._buf)
        self.reset()
        return out


def clean_text(text: str) -> str:
    """Drop emotion tags and reasoning; keep markdown and code intact."""
    f = StreamFilter()
    return "".join(v for kind, v in f.feed(text) + f.flush() if kind == "text").strip()


def speech_text(text: str) -> str:
    """Clean text that is also safe to speak or show as a subtitle."""
    text = re.sub(r"[*#{}`【】]", "", clean_text(text)).replace("_", " ")
    return re.sub(r"\s+", " ", text).strip()
