"""Factory for initializing LLM clients seamlessly."""

import os
import logging
from typing import Any

from openai import AsyncOpenAI
# Groq library is practically a drop-in match for AsyncOpenAI
from groq import AsyncGroq

logger = logging.getLogger(__name__)

class LLMFactory:
    """Factory to instantiate LLM clients based on configuration."""

    _clients: dict[str, Any] = {}

    @classmethod
    def get_client(cls, provider: str = "openai") -> Any:
        provider = provider.lower()
        if provider in cls._clients:
            return cls._clients[provider]
        
        if provider == "groq":
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise EnvironmentError("GROQ_API_KEY environment variable is not set.")
            logger.info("Initializing AsyncGroq client")
            client = AsyncGroq(api_key=api_key)
        
        elif provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise EnvironmentError("OPENAI_API_KEY environment variable is not set.")
            logger.info("Initializing AsyncOpenAI client")
            client = AsyncOpenAI(api_key=api_key)
        
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")

        cls._clients[provider] = client
        return client
