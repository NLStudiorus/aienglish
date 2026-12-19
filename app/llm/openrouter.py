"""Compatibility imports for code that still uses the former OpenRouter module path."""

from app.llm.gateway import LLMError, LLMResult, VercelAIGatewayClient

# Kept for older deployments and tests; all requests now go through Vercel AI Gateway.
OpenRouterClient = VercelAIGatewayClient

__all__ = ["LLMError", "LLMResult", "OpenRouterClient", "VercelAIGatewayClient"]
