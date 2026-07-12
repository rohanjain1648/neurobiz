"""
Input normalization: turn any of the three accepted input shapes
(prompt | document | conversation) into a common `NormalizedInput`.

The "effective query" is the anchor used for context-relevance scoring:
  * conversation -> the last user message (what the assistant must answer)
  * explicit `query` argument always wins
  * otherwise -> the first substantive sentence as a topic anchor
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .schemas import InputType, Message, NormalizedInput
from .segmentation import split_sentences

_VALID_ROLES = {"system", "user", "assistant", "tool", "function", "document"}


def _first_sentence(text: str) -> str:
    sents = split_sentences(text)
    for s in sents:
        if len(s.split()) >= 3:
            return s
    return sents[0] if sents else text[:200]


def normalize(
    *,
    text: Optional[str] = None,
    messages: Optional[List[Dict[str, str]]] = None,
    input_type: InputType = InputType.prompt,
    query: Optional[str] = None,
) -> NormalizedInput:
    if messages:
        msgs: List[Message] = []
        for i, m in enumerate(messages):
            role = str(m.get("role", "user")).lower().strip()
            if role not in _VALID_ROLES:
                role = "user"
            msgs.append(Message(role=role, content=str(m.get("content", "")), index=i))
        raw_text = "\n".join(f"{m.role}: {m.content}" for m in msgs)
        # effective query: a real task exists (last user turn) -> relevance filtering allowed
        eff_query = query
        has_query = bool(query)
        if not eff_query:
            user_msgs = [m for m in msgs if m.role == "user"]
            if user_msgs:
                eff_query = user_msgs[-1].content
                has_query = True
            else:
                eff_query = msgs[-1].content if msgs else ""
        return NormalizedInput(
            input_type=InputType.conversation,
            messages=msgs,
            query=eff_query or "",
            raw_text=raw_text,
            has_query=has_query,
        )

    # single-blob text input (prompt or document)
    text = text or ""
    role = "document" if input_type == InputType.document else "user"
    msgs = [Message(role=role, content=text, index=0)]
    # Without an explicit query, we anchor relevance on the first sentence for
    # *scoring/evidence only*; has_query=False so filtering won't drop real content.
    eff_query = query or _first_sentence(text)
    return NormalizedInput(
        input_type=input_type,
        messages=msgs,
        query=eff_query or "",
        raw_text=text,
        has_query=bool(query),
    )


def flatten(norm: NormalizedInput) -> str:
    """Reconstruct a plain-text form of the (possibly multi-message) input."""
    if norm.input_type == InputType.conversation:
        return "\n".join(f"{m.role}: {m.content}" for m in norm.messages)
    return norm.messages[0].content if norm.messages else norm.raw_text
