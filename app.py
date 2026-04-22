from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import settings
from src.llm_client import LLMClient


st.set_page_config(page_title="Parameter Tuning Demo", layout="wide")
st.title("Интерактивная демонстрация: Parameter Tuning")

st.markdown(
    f"""
Проект работает в режиме **{settings.backend_mode}**.

- **mock** — полностью воспроизводимый режим без API и без ключей;
- **real_api** — опциональный режим для дополнительной проверки на реальной модели.

Демонстрация нужна не вместо основного эксперимента, а как быстрый способ увидеть,
как изменение параметров влияет на конкретный ответ.
"""
)

tab1, tab2 = st.tabs(["Просмотр результатов", "Ручной запуск"])

with tab1:
    results_dir = Path(settings.output_dir)
    files = sorted(results_dir.glob("*_results.csv"))

    if not files:
        st.info("Пока нет сохранённых результатов. Сначала запустите эксперимент: python -m src.experiment")
    else:
        selected_file = st.selectbox(
            "Выберите файл результатов",
            options=[str(f) for f in files],
            index=len(files) - 1,
        )
        df = pd.read_csv(selected_file)

        st.subheader("Сырые результаты")
        st.dataframe(df, use_container_width=True)

        st.subheader("Средние метрики")
        summary = (
            df.groupby(["task_type", "temperature", "top_p"], as_index=False)["overall_score"]
            .mean()
            .sort_values("overall_score", ascending=False)
        )
        st.dataframe(summary, use_container_width=True)

        st.subheader("Быстрые выводы")
        best_per_type = (
            df.groupby(
                ["task_type", "temperature", "top_p", "presence_penalty", "frequency_penalty"],
                as_index=False,
            )["overall_score"]
            .mean()
            .sort_values(["task_type", "overall_score"], ascending=[True, False])
            .groupby("task_type")
            .head(1)
        )
        st.dataframe(best_per_type, use_container_width=True)

        st.subheader("Графики из последнего анализа")
        plot_dir = Path(settings.plots_dir)
        plot_files = sorted(plot_dir.glob("*.png"))
        if plot_files:
            chosen_plot = st.selectbox("Выберите график", [str(p) for p in plot_files])
            st.image(chosen_plot, use_container_width=True)
        else:
            st.info("Графики ещё не построены. Запустите python -m src.analysis")

with tab2:
    st.subheader("Одиночный запуск")
    system_prompt = st.text_area(
        "System prompt",
        value="Ты отвечаешь кратко и точно.",
        height=120,
    )
    user_prompt = st.text_area(
        "User prompt",
        value="Назови столицу Австралии. Ответь одним предложением не длиннее 12 слов.",
        height=140,
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        temperature = st.slider("temperature", 0.0, 1.5, 0.3, 0.1)
    with col2:
        top_p = st.slider("top_p", 0.1, 1.0, 1.0, 0.1)
    with col3:
        presence_penalty = st.slider("presence_penalty", 0.0, 2.0, 0.0, 0.1)
    with col4:
        frequency_penalty = st.slider("frequency_penalty", 0.0, 2.0, 0.0, 0.1)

    max_tokens = st.slider("max_tokens", 32, 512, 180, 8)

    if st.button("Сгенерировать ответ"):
        try:
            client = LLMClient()
            result = client.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                top_p=top_p,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                max_tokens=max_tokens,
            )
            st.success(f"Ответ получен ({result['backend_mode']})")
            st.write(result["text"])

            st.caption(
                "Ожидаемая логика: низкая temperature обычно делает ответ стабильнее, а высокая — разнообразнее, но менее дисциплинированным по формату."
            )
        except Exception as e:
            st.error(f"Ошибка запуска: {e}")
