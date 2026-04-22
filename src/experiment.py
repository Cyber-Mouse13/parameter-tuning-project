from __future__ import annotations

import itertools
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .config import settings
from .llm_client import LLMClient
from .metrics import score_output


def load_tasks(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_param_grid() -> list[dict]:
    """
    Сетка небольшая, но достаточная для учебного исследования.

    В ней есть как "осторожные" настройки, так и более свободные,
    поэтому различия между типами задач заметны даже в mock-режиме.
    """
    temperatures = [0.0, 0.3, 0.7]
    top_ps = [0.8, 1.0]
    presence_penalties = [0.0, 0.6]
    frequency_penalties = [0.0, 0.5]

    grid = []
    for t, p, pp, fp in itertools.product(
        temperatures, top_ps, presence_penalties, frequency_penalties
    ):
        grid.append(
            {
                "temperature": t,
                "top_p": p,
                "presence_penalty": pp,
                "frequency_penalty": fp,
                "max_tokens": 180,
            }
        )
    return grid


def ensure_dirs() -> None:
    Path(settings.output_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.plots_dir).mkdir(parents=True, exist_ok=True)


def run_experiment() -> tuple[pd.DataFrame, str]:
    ensure_dirs()
    tasks = load_tasks(settings.tasks_path)
    grid = build_param_grid()
    client = LLMClient()

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    results: list[dict] = []

    total_runs = len(tasks) * len(grid)
    print(f"Режим запуска: {settings.backend_mode}")
    print(f"Количество задач: {len(tasks)}")
    print(f"Количество конфигураций: {len(grid)}")
    print(f"Всего генераций: {total_runs}")

    iterator = ((task, params) for task in tasks for params in grid)
    for task, params in tqdm(iterator, total=total_runs, desc="Запуск экспериментов"):
            response = client.generate(
                task["system_prompt"],
                task["user_prompt"],
                **params,
            )
            output = response["text"]
            metrics = score_output(task["task_type"], output, task["constraints"])

            row = {
                "run_id": run_id,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "backend_mode": response["backend_mode"],
                "model_name": response["model"],
                "task_id": task["task_id"],
                "task_type": task["task_type"],
                "task_title": task["title"],
                "system_prompt": task["system_prompt"],
                "user_prompt": task["user_prompt"],
                "output_text": output,
                **params,
                **metrics,
            }
            results.append(row)

    df = pd.DataFrame(results)

    csv_path = Path(settings.output_dir) / f"{run_id}_results.csv"
    jsonl_path = Path(settings.output_dir) / f"{run_id}_results.jsonl"

    df.to_csv(csv_path, index=False, encoding="utf-8")

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\nГотово. CSV: {csv_path}")
    print(f"Готово. JSONL: {jsonl_path}")
    return df, run_id


if __name__ == "__main__":
    run_experiment()
