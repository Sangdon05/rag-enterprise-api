import os

from dotenv import load_dotenv

load_dotenv()


class Settings:
    API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-6-luna")
    REASONING_EFFORT: str = os.getenv("REASONING_EFFORT", "none")
    # 재현 가능한 출력을 위해 temperature는 0으로 고정한다 (환경 변수로 바꾸지 않음).
    # gpt-6-luna는 reasoning_effort가 "none"일 때만 temperature=0을 허용하고,
    # 그 외 값에서는 "Only the default (1) value is supported" 400 오류가 난다.
    LLM_TEMPERATURE: float = 0.0

    def __init__(self) -> None:
        if self.REASONING_EFFORT != "none":
            raise ValueError(
                f"REASONING_EFFORT는 'none'이어야 합니다 (현재: '{self.REASONING_EFFORT}'). "
                "temperature=0 고정 설정은 reasoning_effort='none'에서만 지원됩니다."
            )

    DATABASE_URL: str = os.getenv(
        "DATABASE_URL", "postgresql+psycopg://postgres:postgres@localhost:5432/postgres"
    )

    CHATBOT_COLLECTION: str = os.getenv("CHATBOT_COLLECTION", "company_policies")
    RECOMMEND_COLLECTION: str = os.getenv("RECOMMEND_COLLECTION", "product_catalog")


settings = Settings()
