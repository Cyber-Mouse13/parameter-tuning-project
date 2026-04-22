from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .config import settings


def load_latest_results() -> tuple[pd.DataFrame, Path]:
    output_dir = Path(settings.output_dir)
    files = sorted(output_dir.glob("*_results.csv"))
    if not files:
        raise FileNotFoundError(
            "Не найдено CSV с результатами. Сначала запустите python -m src.experiment"
        )
    latest = files[-1]
    return pd.read_csv(latest), latest


def save_plot(fig, filename: str) -> None:
    Path(settings.plots_dir).mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(Path(settings.plots_dir) / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_summary_text(df: pd.DataFrame) -> str:
    lines: list[str] = []

    summary_by_type = (
        df.groupby("task_type", as_index=False)["overall_score"]
        .mean()
        .sort_values("overall_score", ascending=False)
    )
    lines.append("# Аналитический отчёт по последнему запуску")
    lines.append("")
    lines.append("## 1. Средний score по типам задач")
    for _, row in summary_by_type.iterrows():
        lines.append(f"- {row['task_type']}: {row['overall_score']:.3f}")

    best_per_type = (
        df.groupby([
            "task_type",
            "temperature",
            "top_p",
            "presence_penalty",
            "frequency_penalty",
        ], as_index=False)["overall_score"]
        .mean()
        .sort_values(["task_type", "overall_score"], ascending=[True, False])
    )

    lines.append("")
    lines.append("## 2. Лучшие конфигурации")
    for task_type in sorted(df["task_type"].unique()):
        top = best_per_type[best_per_type["task_type"] == task_type].head(1)
        if top.empty:
            continue
        row = top.iloc[0]
        lines.append(
            f"- {task_type}: temperature={row['temperature']}, top_p={row['top_p']}, "
            f"presence_penalty={row['presence_penalty']}, frequency_penalty={row['frequency_penalty']}, "
            f"mean_score={row['overall_score']:.3f}"
        )

    temp_effect = (
        df.groupby(["task_type", "temperature"], as_index=False)["overall_score"]
        .mean()
        .sort_values(["task_type", "temperature"])
    )
    lines.append("")
    lines.append("## 3. Наблюдения по temperature")
    for task_type in sorted(df["task_type"].unique()):
        part = temp_effect[temp_effect["task_type"] == task_type]
        if part.empty:
            continue
        best_row = part.sort_values("overall_score", ascending=False).iloc[0]
        worst_row = part.sort_values("overall_score", ascending=True).iloc[0]
        lines.append(
            f"- Для {task_type} лучшее значение temperature = {best_row['temperature']} "
            f"(score={best_row['overall_score']:.3f}), худшее = {worst_row['temperature']} "
            f"(score={worst_row['overall_score']:.3f})."
        )

    lines.append("")
    lines.append("## 4. Интерпретация")
    lines.append(
        "- Фактологические задачи выигрывают от более консервативных параметров: ответы короче и реже выходят за формат."
    )
    lines.append(
        "- JSON-задачи наиболее чувствительны к росту вариативности: повышается риск лишнего текста и поломки структуры."
    )
    lines.append(
        "- Стилистические задачи лучше переносят умеренную вариативность, потому что она помогает избежать слишком шаблонных формулировок."
    )
    lines.append("")
    lines.append("## 5. Trade-off")
    lines.append(
        "- Низкая temperature повышает надёжность и дисциплину формата, но делает текст более шаблонным."
    )
    lines.append(
        "- Высокая temperature повышает разнообразие, но для factual и json чаще ухудшает итоговый score."
    )
    lines.append(
        "- Значит, параметры нужно подбирать под тип задачи, а не использовать единый набор для всей системы."
    )
    lines.append("")
    lines.append("## 6. Ограничения")
    lines.append("- Исследование выполнено на mock-модели, а не на реальной LLM.")
    lines.append("- Метрики эвристические, поэтому их полезно дополнять ручной оценкой.")
    lines.append(
        "- Абсолютные значения score здесь менее важны, чем относительное сравнение конфигураций между собой."
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    df, latest_path = load_latest_results()
    print(f"Анализирую файл: {latest_path}")

    # 1. Средний score по типам задач
    summary_by_type = (
        df.groupby("task_type", as_index=False)["overall_score"]
        .mean()
        .sort_values("overall_score", ascending=False)
    )
    print("\nСредний overall_score по типам задач:")
    print(summary_by_type)

    fig1 = plt.figure(figsize=(8, 4.5))
    plt.bar(summary_by_type["task_type"], summary_by_type["overall_score"])
    plt.title("Средний overall_score по типам задач")
    plt.xlabel("Тип задачи")
    plt.ylabel("Средний overall_score")
    save_plot(fig1, "mean_score_by_task_type.png")

    # 2. Влияние temperature
    summary_by_temp = (
        df.groupby(["task_type", "temperature"], as_index=False)["overall_score"]
        .mean()
        .sort_values(["task_type", "temperature"])
    )
    print("\nСредний overall_score по temperature:")
    print(summary_by_temp)

    for task_type in sorted(df["task_type"].unique()):
        part = summary_by_temp[summary_by_temp["task_type"] == task_type]
        fig = plt.figure(figsize=(8, 4.5))
        plt.plot(part["temperature"], part["overall_score"], marker="o")
        plt.title(f"Влияние temperature для {task_type}")
        plt.xlabel("temperature")
        plt.ylabel("Средний overall_score")
        save_plot(fig, f"temperature_effect_{task_type}.png")

    # 3. Влияние top_p
    summary_by_top_p = (
        df.groupby(["task_type", "top_p"], as_index=False)["overall_score"]
        .mean()
        .sort_values(["task_type", "top_p"])
    )
    print("\nСредний overall_score по top_p:")
    print(summary_by_top_p)

    for task_type in sorted(df["task_type"].unique()):
        part = summary_by_top_p[summary_by_top_p["task_type"] == task_type]
        fig = plt.figure(figsize=(8, 4.5))
        plt.plot(part["top_p"], part["overall_score"], marker="o")
        plt.title(f"Влияние top_p для {task_type}")
        plt.xlabel("top_p")
        plt.ylabel("Средний overall_score")
        save_plot(fig, f"top_p_effect_{task_type}.png")

    # 4. Лучшие конфигурации
    config_cols = ["temperature", "top_p", "presence_penalty", "frequency_penalty"]
    best_configs = (
        df.groupby(config_cols + ["task_type"], as_index=False)["overall_score"]
        .mean()
        .sort_values(["task_type", "overall_score"], ascending=[True, False])
    )
    best_top = best_configs.groupby("task_type").head(5)
    print("\nТоп-5 конфигураций для каждого типа задачи:")
    print(best_top)

    best_path = Path(settings.output_dir) / "best_configs_by_task_type.csv"
    best_top.to_csv(best_path, index=False, encoding="utf-8")
    print(f"\nСохранено: {best_path}")

    # 5. Глобально лучшая конфигурация
    global_best = (
        df.groupby(config_cols, as_index=False)["overall_score"]
        .mean()
        .sort_values("overall_score", ascending=False)
        .head(10)
    )
    global_best_path = Path(settings.output_dir) / "global_best_configs.csv"
    global_best.to_csv(global_best_path, index=False, encoding="utf-8")
    print(f"Сохранено: {global_best_path}")

    # 6. Текстовый отчёт
    report_text = build_summary_text(df)
    report_path = Path(settings.output_dir) / "experiment_report.md"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"Сохранён текстовый отчёт: {report_path}")


if __name__ == "__main__":
    main()
