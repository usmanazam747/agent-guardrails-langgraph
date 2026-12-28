from __future__ import annotations

import os

from langchain_core.language_models import BaseChatModel
from openai import APIConnectionError


def is_outage(exc: Exception) -> bool:
    """True if another provider may be tried: rate limit, server error, timeout, no connection.
    Refusals and bad requests (4xx) and our own bugs are not outages."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in (408, 429) or status >= 500
    return isinstance(exc, APIConnectionError | ConnectionError | TimeoutError)


def build_models() -> list[BaseChatModel]:
    """Providers in failover order: Azure OpenAI first if configured, then OpenAI."""
    models: list[BaseChatModel] = []
    if os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_DEPLOYMENT"):
        from langchain_openai import AzureChatOpenAI

        models.append(
            AzureChatOpenAI(
                azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"], temperature=0, max_retries=0
            )
        )
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        models.append(
            ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0, max_retries=0)
        )
    if not models:
        raise RuntimeError(
            "Set OPENAI_API_KEY and/or AZURE_OPENAI_API_KEY + AZURE_OPENAI_DEPLOYMENT"
        )
    return models
