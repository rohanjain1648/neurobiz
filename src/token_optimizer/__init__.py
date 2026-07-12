"""
token_optimizer
================
An offline-first LLM token & context optimization pipeline.

Public API
----------
>>> from token_optimizer import optimize
>>> result = optimize("Please kindly summarize the following ...", input_type="prompt")
>>> result.token_savings
42

The package is designed to run with **no external API keys** and **no GPU**.
Embeddings default to a TF-IDF backend (scikit-learn); SentenceTransformers is an
optional upgrade if `torch` is installed.
"""
from .optimizer import optimize, Optimizer
from .schemas import OptimizeRequest, OptimizeResponse, InputType

__all__ = [
    "optimize",
    "Optimizer",
    "OptimizeRequest",
    "OptimizeResponse",
    "InputType",
]

__version__ = "1.0.0"
