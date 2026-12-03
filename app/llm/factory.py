from app.config import settings
from app.llm.base import LLMClient


def get_llm_client() -> LLMClient:
    provider = settings.llm_provider.lower()

    if provider == "ollama":
        from app.llm.ollama import OllamaClient

        return OllamaClient(base_url=settings.ollama_url, model=settings.llm_model)

    if provider == "anthropic":
        from app.llm.anthropic_client import AnthropicClient

        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic")
        return AnthropicClient(api_key=settings.anthropic_api_key, model=settings.llm_model)

    if provider == "openai":
        from app.llm.openai_client import OpenAIClient

        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        return OpenAIClient(api_key=settings.openai_api_key, model=settings.llm_model)

    if provider == "azure_openai":
        from openai import AzureOpenAI, OpenAI

        from app.llm.openai_client import OpenAIClient

        missing = [
            name
            for name, value in [
                ("AZURE_OPENAI_ENDPOINT", settings.azure_openai_endpoint),
                ("AZURE_OPENAI_API_KEY", settings.azure_openai_api_key),
                ("AZURE_OPENAI_DEPLOYMENT", settings.azure_openai_deployment),
            ]
            if not value
        ]
        if missing:
            raise ValueError(f"{', '.join(missing)} required when LLM_PROVIDER=azure_openai")
        endpoint = settings.azure_openai_endpoint.rstrip("/")
        if endpoint.endswith("/openai/v1"):
            # Azure's v1 API (what Microsoft Foundry shows by default) speaks the
            # plain OpenAI protocol and takes no api-version.
            client = OpenAI(base_url=endpoint + "/", api_key=settings.azure_openai_api_key)
        else:
            client = AzureOpenAI(
                azure_endpoint=endpoint,
                api_key=settings.azure_openai_api_key,
                api_version=settings.azure_openai_api_version,
            )
        # Azure routes requests by deployment name, so that is the "model" here.
        return OpenAIClient(model=settings.azure_openai_deployment, client=client)

    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r}")
