"""应用配置：pydantic-settings 统一读取环境变量/`.env` 并做启动期校验。"""
from __future__ import annotations

from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
_INSECURE_ENVS = ("dev", "development", "test")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_env: str = "development"
    deepseek_api_key: str | None = None
    deepseek_base_url: str | None = None

    agent_model: str = "deepseek-chat"
    recursion_limit: int = Field(default=10, ge=1)
    max_tokens: int = Field(default=2000, ge=1)
    max_message_chars: int = Field(default=8000, ge=1)
    history_trigger_messages: int = Field(default=20, ge=2)
    history_keep_messages: int = Field(default=10, ge=1)

    enable_query_rewrite: bool = True
    query_rewrite_model: str | None = None
    query_rewrite_timeout: float = Field(default=5.0, gt=0)

    # 回答层充分性检查尚未完成全量校准（需 API 余额跑 eval_agent 消融），默认关闭；
    # 确认收益/误拒率后再显式置 ENABLE_SUFFICIENCY_CHECK=1 开启。
    enable_sufficiency_check: bool = False
    sufficiency_model: str | None = None
    sufficiency_timeout: float = Field(default=5.0, gt=0)

    rate_limit_per_minute: int = Field(default=20, ge=1)

    mysql_host: str = "localhost"
    mysql_port: int = 3306
    mysql_user: str = "root"
    mysql_password: str = "root123"
    mysql_database: str = "agent"
    mysql_pool_size: int = Field(default=5, ge=1)

    redis_host: str = "localhost"
    redis_port: int = 6379

    # 设置后 /metrics 需要 Authorization: Bearer <METRICS_TOKEN>（默认空=开放，便于本地/内网抓取）
    metrics_token: str | None = None

    data_dir: str = ""
    cors_origins: str = "http://localhost:8000,http://127.0.0.1:8000"

    @model_validator(mode="after")
    def _validate_relations(self) -> "Settings":
        if self.history_keep_messages >= self.history_trigger_messages:
            raise ValueError("HISTORY_KEEP_MESSAGES 必须小于 HISTORY_TRIGGER_MESSAGES")
        return self

    @property
    def allow_insecure_defaults(self) -> bool:
        return self.app_env.lower() in _INSECURE_ENVS

    @property
    def cors_origin_list(self) -> list[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        if not self.allow_insecure_defaults:
            if not origins or "*" in origins:
                raise ValueError("生产环境 CORS_ORIGINS 必须配置显式白名单，禁止 *")
        return origins

    @property
    def rewrite_model_name(self) -> str:
        return self.query_rewrite_model or self.agent_model

    @property
    def sufficiency_model_name(self) -> str:
        return self.sufficiency_model or self.agent_model


settings = Settings()
