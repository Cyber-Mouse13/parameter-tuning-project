from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any

from .config import settings

try:
    from openai import OpenAI  # type: ignore
except Exception:  # pragma: no cover
    OpenAI = None


class LLMClient:
    """
    Клиент проекта работает в двух режимах:

    1) mock — основной и рекомендуемый режим для учебной сдачи;
    2) real_api — опциональный режим, если у пользователя есть ключ и он хочет
       сравнить результаты с настоящей моделью.

    Mock-режим не является случайной заглушкой. Он специально моделирует
    несколько типичных эффектов parameter tuning:

    - low temperature -> стабильнее и короче;
    - high temperature -> разнообразнее, но с большим риском лишнего текста;
    - high top_p -> более свободный словарь и выше шанс сломать строгий формат;
    - presence_penalty -> переформулировки и меньше буквального повторения;
    - frequency_penalty -> меньше повторов, но иногда теряется естественность.
    """

    def __init__(self) -> None:
        self.model_name = settings.model_name
        self.backend_mode = settings.backend_mode
        self.client = None

        if self.backend_mode == "real_api":
            if not settings.api_key:
                raise ValueError(
                    "Для режима real_api нужен OPENAI_API_KEY. Либо добавьте ключ, либо используйте MOCK_MODE=true."
                )
            if OpenAI is None:
                raise ImportError(
                    "Пакет openai не установлен. Установите зависимости или используйте MOCK_MODE=true."
                )
            self.client = OpenAI(api_key=settings.api_key, base_url=settings.base_url)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        top_p: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        max_tokens: int = 200,
    ) -> dict[str, Any]:
        if self.backend_mode == "real_api":
            return self._generate_real(
                system_prompt,
                user_prompt,
                temperature=temperature,
                top_p=top_p,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                max_tokens=max_tokens,
            )
        return self._generate_mock(
            system_prompt,
            user_prompt,
            temperature=temperature,
            top_p=top_p,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            max_tokens=max_tokens,
        )

    def _generate_real(self, system_prompt: str, user_prompt: str, **params: Any) -> dict[str, Any]:
        assert self.client is not None
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **params,
        )
        text = response.choices[0].message.content or ""
        return {
            "text": text.strip(),
            "model": self.model_name,
            "backend_mode": "real_api",
            "usage": getattr(response, "usage", None),
        }

    def _generate_mock(self, system_prompt: str, user_prompt: str, **params: Any) -> dict[str, Any]:
        seed_source = json.dumps(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                **params,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        seed = int(hashlib.md5(seed_source.encode("utf-8")).hexdigest()[:8], 16)
        rng = random.Random(seed)

        task_type = self._detect_task_type(system_prompt, user_prompt)
        if task_type == "json":
            text = self._mock_json(user_prompt, rng=rng, **params)
        elif task_type == "style":
            text = self._mock_style(user_prompt, rng=rng, **params)
        else:
            text = self._mock_factual(user_prompt, rng=rng, **params)

        return {
            "text": self._trim_words(text, max_tokens=max(8, int(params.get("max_tokens", 200) * 0.75))),
            "model": f"mock-parameter-tuning-simulator:{self.model_name}",
            "backend_mode": "mock",
            "usage": None,
        }

    @staticmethod
    def _detect_task_type(system_prompt: str, user_prompt: str) -> str:
        text = f"{system_prompt} {user_prompt}".casefold()
        if "json" in text:
            return "json"
        if any(token in text for token in ["стиле", "перепиши", "разговорным", "marketing", "friendly"]):
            return "style"
        return "factual"

    @staticmethod
    def _trim_words(text: str, max_tokens: int) -> str:
        words = text.split()
        return " ".join(words[:max_tokens])

    def _mock_factual(
        self,
        prompt: str,
        *,
        temperature: float,
        top_p: float,
        presence_penalty: float,
        frequency_penalty: float,
        rng: random.Random,
        **_: Any,
    ) -> str:
        qa_map = [
            ("столицу австралии", "Канберра."),
            ("гагарин", "Юрий Гагарин совершил первый полёт в космос в 1961 году."),
            ("символ у золота", "Au."),
            ("крупнейшей в солнечной системе", "Юпитер."),
        ]
        base = "Не удалось определить ответ."
        prompt_cf = prompt.casefold()
        for needle, answer in qa_map:
            if needle in prompt_cf:
                base = answer
                break

        variants = [base]
        if "Канберра" in base:
            variants += [
                "Столица Австралии — Канберра.",
                "Правильный ответ: Канберра.",
                "Канберра, а не Сидней.",
            ]
        elif "1961" in base:
            variants += [
                "Это произошло в 1961 году.",
                "Первый полёт Гагарина состоялся в 1961 году.",
                "Если кратко, это 1961 год.",
            ]
        elif "Au" in base:
            variants += [
                "Химический символ золота — Au.",
                "У золота символ Au.",
            ]
        elif "Юпитер" in base:
            variants += [
                "Крупнейшая планета — Юпитер.",
                "Это Юпитер.",
            ]

        # Базовая устойчивость: низкая temperature + ограниченный top_p дают
        # минимальную вариативность и наилучшее следование формату.
        if temperature <= 0.2 and top_p <= 0.9:
            response = base
        elif temperature <= 0.4:
            response = variants[min(1, len(variants) - 1)]
        else:
            response = rng.choice(variants)

        # Более высокий top_p и temperature увеличивают свободу и риск болтливости.
        verbosity_risk = 0.10 + 0.35 * min(1.0, temperature) + 0.20 * max(0.0, top_p - 0.8) / 0.2
        if rng.random() < verbosity_risk:
            noisy_additions = [
                " Это общеизвестный факт.",
                " Обычно это вспоминают на уроках географии.",
                " Хотя люди иногда ошибочно называют другой вариант.",
                " Если нужен совсем короткий ответ, этого достаточно.",
            ]
            response += rng.choice(noisy_additions)

        # Presence penalty имитирует склонность к переформулировке.
        if presence_penalty >= 0.5 and rng.random() < 0.40:
            response = (
                response.replace("Юпитер", "планета Юпитер")
                .replace("Канберра", "город Канберра")
                .replace("Au", "символ Au")
            )

        # Frequency penalty убирает повторы, но иногда делает формулировку суше.
        if frequency_penalty >= 0.4 and rng.random() < 0.35:
            response = re.sub(r"\b(год|ответ)\b", "", response)
            response = re.sub(r"\s+", " ", response).strip()

        # При высокой случайности возможны лёгкие промахи по краткости.
        if temperature >= 0.7 and top_p >= 1.0 and rng.random() < 0.25:
            response += " Это базовый справочный ответ."

        return response.strip()

    def _mock_json(
        self,
        prompt: str,
        *,
        temperature: float,
        top_p: float,
        presence_penalty: float,
        frequency_penalty: float,
        rng: random.Random,
        **_: Any,
    ) -> str:
        if "event, day, time, location" in prompt:
            payload = {
                "event": "встреча с командой продукта",
                "day": "пятница",
                "time": "15:30",
                "location": "Orion",
            }
        elif "category, urgency, needs_human" in prompt:
            payload = {
                "category": "account_access",
                "urgency": "medium",
                "needs_human": True,
            }
        elif "items_count, items, drink" in prompt:
            payload = {
                "items_count": 3,
                "items": ["2 большие пиццы пепперони"],
                "drink": "1 кола 0.5",
            }
        elif "topic, action, metric" in prompt:
            payload = {
                "topic": "инфраструктура",
                "action": "открыла новый дата-центр",
                "metric": "сократила задержки API на 18%",
            }
        else:
            payload = {"status": "ok"}

        json_text = json.dumps(payload, ensure_ascii=False)

        # Строгий режим: низкая temperature и ограниченный top_p почти всегда сохраняют формат.
        if temperature <= 0.2 and top_p <= 0.9:
            return json_text

        mode_roll = rng.random()
        format_risk = 0.10 + 0.25 * min(1.0, temperature) + 0.20 * max(0.0, top_p - 0.8) / 0.2

        # При высокой вариативности модель чаще добавляет лишний поясняющий текст.
        if mode_roll < format_risk * 0.45:
            return f"Вот результат: {json_text}"

        # Presence penalty иногда уводит модель в неполную переформулировку структуры.
        if presence_penalty >= 0.5 and mode_roll < 0.45 + format_risk * 0.15:
            broken = dict(payload)
            if broken:
                broken.pop(next(iter(broken)))
            return json.dumps(broken, ensure_ascii=False)

        # Frequency penalty иногда делает ответ слишком "компактным" и ломает JSON-кавычки.
        if frequency_penalty >= 0.4 and mode_roll < 0.30 + format_risk * 0.10:
            return json_text.replace('"', "")

        if top_p >= 1.0 and temperature >= 0.3 and mode_roll < 0.70:
            return json_text + "\nГотово."

        return json_text

    def _mock_style(
        self,
        prompt: str,
        *,
        temperature: float,
        top_p: float,
        presence_penalty: float,
        frequency_penalty: float,
        rng: random.Random,
        **_: Any,
    ) -> str:
        prompt_cf = prompt.casefold()

        if "формальном деловом стиле" in prompt_cf:
            options = [
                "Здравствуйте. Сообщаем, что отчёт будет направлен завтра утром.",
                "Здравствуйте. Отчёт будет отправлен завтра утром из-за небольшой задержки.",
                "Здравствуйте. Направим отчёт завтра утром, так как срок немного сместился.",
            ]
        elif "дружелюбным и разговорным" in prompt_cf:
            options = [
                "Спасибо за сообщение. Мы получили ваш запрос и пришлём ответ в течение двух дней.",
                "Ваш запрос уже у нас. Ответ отправим в течение двух рабочих дней.",
                "Спасибо, запрос получен. Вернёмся с ответом в ближайшие пару дней.",
            ]
        elif "маркетинговом стиле" in prompt_cf:
            options = [
                "Приложение помогает легко планировать задачи и держать привычки под контролем.",
                "Это приложение упрощает планирование задач и помогает отслеживать привычки каждый день.",
                "Приложение для задач и привычек, которое помогает держать всё под рукой.",
            ]
        else:
            options = [
                "Проблема на сервере была устранена, и обновление уже развёрнуто.",
                "Ошибка была оперативно исправлена, после чего изменения загрузили на сервер.",
                "Техническая ошибка устранена, обновлённая версия уже размещена на сервере.",
            ]

        # Для style-задач умеренная вариативность полезнее, чем для factual/json.
        if temperature <= 0.2:
            response = options[0]
        elif temperature <= 0.5:
            response = options[1 if len(options) > 1 else 0]
        else:
            response = rng.choice(options)

        creativity_bonus = 0.05 + 0.20 * min(1.0, temperature) + 0.10 * max(0.0, top_p - 0.8) / 0.2
        if rng.random() < creativity_bonus:
            additions = [
                " Решение уже доступно пользователям.",
                " Это делает сообщение более понятным для читателя.",
                " Тон остаётся естественным и доброжелательным.",
            ]
            response += rng.choice(additions)

        if presence_penalty >= 0.5 and rng.random() < 0.30:
            response = response.replace("ответ", "ответ пользователям").replace("приложение", "сервис")

        if frequency_penalty >= 0.4 and rng.random() < 0.35:
            response = response.replace("уже", "")
            response = re.sub(r"\s+", " ", response).strip()

        if top_p >= 1.0 and temperature >= 0.7 and rng.random() < 0.25:
            response = response.replace("Здравствуйте.", "Добрый день.")

        return response.strip()
