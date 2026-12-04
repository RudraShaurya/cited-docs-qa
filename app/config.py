from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str

    llm_provider: str = "ollama"
    llm_model: str = "llama3.1:8b"
    ollama_url: str = "http://localhost:11434"
    anthropic_api_key: str = ""
    openai_api_key: str = ""

    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_deployment: str = ""
    azure_openai_api_version: str = "2024-10-21"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    chunk_size_tokens: int = 450
    chunk_overlap_tokens: int = 60

    retrieval_top_k: int = 5
    refusal_min_similarity: float = 0.35

    # POST /documents. Disabled in the public Azure deployment so strangers
    # can't add files to the index.
    allow_uploads: bool = True

    # The only directory the agent's create_summary_report tool may write to.
    report_dir: str = "reports"

    agent_max_steps: int = 8
    agent_max_tool_calls: int = 16

    # Set in Azure (Container Apps) to export traces to Application Insights.
    applicationinsights_connection_string: str = ""

    # USD per million tokens, used to report cost per request. Defaults are
    # gpt-4.1-mini list prices; set them to your deployment's actual prices.
    llm_input_usd_per_mtok: float = 0.40
    llm_output_usd_per_mtok: float = 1.60


settings = Settings()
