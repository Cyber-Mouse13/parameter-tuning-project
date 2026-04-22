from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv


load_dotenv()


def _parse_bool(value: str | None, default: bool = True) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass
class Settings:
    """
    Централизованная конфигурация проекта.

    По умолчанию проект запускается в mock-режиме. Это сознательное решение:
    преподаватель или любой другой пользователь может воспроизвести результаты
    без внешних API, платных ключей и нестабильных сервисов.
    """

    mock_mode: bool = _parse_bool(os.getenv("MOCK_MODE"), default=True)
    api_key: str | None = os.getenv("OPENAI_API_KEY")
    base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model_name: str = os.getenv("MODEL_NAME", "gpt-4o-mini")
    output_dir: str = os.getenv("OUTPUT_DIR", "results/runs")
    plots_dir: str = os.getenv("PLOTS_DIR", "results/plots")
    tasks_path: str = os.getenv("TASKS_PATH", "data/tasks.json")

    @property
    def backend_mode(self) -> str:
        return "mock" if self.mock_mode else "real_api"


settings = Settings()
