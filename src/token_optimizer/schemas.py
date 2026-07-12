"""
Pydantic schemas for the public API and lightweight internal dataclasses used
throughout the pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #
class InputType(str, Enum):
    prompt = "prompt"
    document = "document"
    conversation = "conversation"


class Strategy(str, Enum):
    summarization = "Summarization"
    filtering = "Filtering"
    chunking = "Chunking"
    rewrite = "Rewrite"
    deduplication = "Deduplication"
    passthrough = "Passthrough"


# --------------------------------------------------------------------------- #
# Internal (non-serialized) dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class Message:
    """A single turn in a conversation (or a synthetic wrapper around a prompt)."""

    role: str            # "system" | "user" | "assistant" | "document"
    content: str
    index: int = 0


@dataclass
class Segment:
    """A sentence-level unit with computed annotations."""

    text: str
    index: int
    role: str = "user"
    tokens: int = 0
    relevance: float = 0.0        # cosine vs the task/query
    cluster: int = -1             # semantic cluster id
    is_duplicate: bool = False
    duplicate_of: Optional[int] = None
    topic: int = 0                # topic-segment id


@dataclass
class NormalizedInput:
    """Result of parsing any raw input into a common structure."""

    input_type: InputType
    messages: List[Message]
    query: str                    # the effective "task/query" used for relevance
    raw_text: str                 # flattened plain text of the whole input
    has_query: bool = False       # True only for a *real* task (explicit or last user turn)


# --------------------------------------------------------------------------- #
# API request / response
# --------------------------------------------------------------------------- #
class OptimizeRequest(BaseModel):
    text: Optional[str] = Field(
        default=None,
        description="Raw prompt or document text. Use this OR `messages`.",
    )
    messages: Optional[List[Dict[str, str]]] = Field(
        default=None,
        description="Conversation as a list of {role, content} objects.",
    )
    input_type: InputType = Field(
        default=InputType.prompt,
        description="One of prompt | document | conversation.",
    )
    model: str = Field(default="gpt-4o", description="Target model for token accounting.")
    query: Optional[str] = Field(
        default=None,
        description="Optional explicit task/query to score context relevance against.",
    )
    target_savings: Optional[float] = Field(
        default=None, description="Override target token-savings percentage (0-100)."
    )
    aggressive: bool = Field(
        default=False,
        description="If true, allow more aggressive compression (lower meaning floor).",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "text": "Please kindly summarize the following report ...",
                    "input_type": "document",
                    "model": "gpt-4o",
                }
            ]
        }
    }


class TechniqueResult(BaseModel):
    name: str
    applied: bool
    tokens_before: int
    tokens_after: int
    savings_tokens: int
    savings_pct: float
    note: str = ""


class OptimizeResponse(BaseModel):
    optimized_prompt: str = Field(description="The optimized text/prompt.")
    token_savings: float = Field(description="Total token reduction percentage (0-100).")
    strategy: str = Field(description="Primary strategy label.")
    strategies_applied: List[str] = Field(default_factory=list)
    original_tokens: int
    optimized_tokens: int
    saved_tokens: int
    meaning_similarity: float = Field(
        description="Cosine similarity between original and optimized text (0-1)."
    )
    meaning_preserved: bool
    explanation: str
    evidence: Dict[str, Any] = Field(default_factory=dict)
    features: Dict[str, Any] = Field(default_factory=dict)
    pipeline: List[TechniqueResult] = Field(default_factory=list)
    elapsed_seconds: float = 0.0
    embedding_backend: str = ""
    tokenizer: str = ""
    warnings: List[str] = Field(default_factory=list)
