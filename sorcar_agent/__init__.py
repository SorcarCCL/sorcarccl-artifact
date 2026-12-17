"""SorcarCCL research-loop agent (standalone; depends only on the Anthropic SDK)."""
from .llm import LLM, BudgetExceeded, DEFAULT_MODEL  # noqa: F401
from .loop import ResearchLoop, STAGES  # noqa: F401
