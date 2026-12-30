# AI Analytics Agent — Global Skill & Toolkit

Универсальный аналитический агент и набор детерминированных `uv run`-инструментов, собранный по итогам пяти дней курса **AI Analytics Week (ШАД / Яндекс, 2026)**, внешнего бенчмарка GitHub/индустрии, ревью Gemini 4 Carbon и принципов Dark Factory.

Основная версия — [сокращённый скилл](skill/SKILL.md) из `2c538f1`. В [парном сравнении BR-15](benchmark/br15-results.md) обе редакции получили 24/24. Новая израсходовала на 33,6% меньше токенов. Замер охватывал основной текст без загрузки справочников. [Результаты BR-11](benchmark/br11-results.md) относятся к прежней редакции `2273918`.

Подробности [подключения данных](skill/references/data-setup.md), [A/B](templates/skills/ab-experiment.md) и [ML](templates/skills/ml-guardrails.md) открываются по задаче. При установке сохраняйте каталог `references` и цели его символьных ссылок.

## Как этим пользоваться (без ручного копирования файлов)

На проверенной машине `~/.local/share/herdr-skills/analytics-llm/ai-analytics-agent` ведёт в `skill/`. Прямых ссылок в `~/.codex/skills` и `~/.gemini/skills` нет. Автовызов в новом чате не проверен. Укажите путь к `skill/SKILL.md` и задачу. Перед обновлением прочитайте [условия совместимости](docs/analytics-checks.md).

> *«Вот описание проекта и файлы `orders.csv`, `users.xlsx` (или: есть read-only доступ к Postgres/ClickHouse) — подключи аналитического агента».*

Агент сам:
1. Создаст изолированную папку `<project>/analytics/` (или `projects/<slug>/`, если у клиента нет репозитория), а тяжёлый слепок `snapshot.duckdb`, `profile.json` и `evidence.jsonl` сложит вне git в `~/.local/state/ai-analytics-agent/<slug>/`.
2. Запустит `scripts/ingest_and_profile.py` (поддерживает `CSV/TSV/Excel/JSON/Parquet/SQLite/DuckDB` и read-only `PostgreSQL/MySQL/ClickHouse` через локальный `.env.analytics`).
3. Проведёт короткое интервью по 2–3 вопроса на базе найденных в `profile.json` «мин» (неполные дни, статусы `enum`, сдвиги дат, дубли) и спросит, нужны ли модули A/B и ML.
4. Соберёт `metrics.yaml`, `changelog.md`, `evals/test_analytics.py` (с мутационными «минами») и будет готов к работе с жёстким стопом `check_slice.py`, защищённым `query_ro.py`, отчётами в `reports/` и независимым критиком для клиентских выводов.

## Структура репозитория

```text
ai-analytics-agent/
├── README.md                          # Этот файл
├── skill/
│   ├── SKILL.md                       # Инструкция аналитика
│   └── references/                    # Загрузка данных, BLUEPRINT, A/B и ML
├── docs/
│   ├── BLUEPRINT.md                   # Полная архитектура и карта всех 5 лекций (v1 → v3)
│   └── ai-analytics-week/             # Конспекты 01–05, synthesis-and-benchmark.md, carbon-review.md
├── scripts/                           # 5 универсальных инструментов (Python 3.13+, uv run, PEP 723)
│   ├── ingest_and_profile.py          # Загрузчик (файлы + RO Postgres/MySQL/ClickHouse) + автопрофайлер «мин»
│   ├── check_slice.py                 # Жёсткий preflight-стоп (_watermarks, сэмплинг, версии, enum, NULL)
│   ├── query_ro.py                    # Read-only SQL (sqlglot AST + DuckDB RO no-external + fan-out + evidence)
│   ├── run_ab.py                      # A/B-модуль на e10v/tea-tasting (ITT/unit_grain, SRM, CUPED, ratio, 2 порога)
│   └── check_ml.py                    # ML-модуль (split-leaks, AST-DSL фичей, кластерный бутстрэп, LLM-judge eval)
├── templates/                         # Базовые текстовые заготовки (AGENTS.md, SKILL.md, metrics.yaml, skills/)
└── sandbox/                           # Проверочный стенд с «минами» и полным набором автотестов
    ├── build_sandbox.py
    ├── metrics.yaml
    ├── changelog.md
    └── test_starter_kit.py
```

Для старых проектов добавьте `base_table` в каждую метрику и пересоберите снимок из исходных данных в новом каталоге. Подробности в [описании проверок](docs/analytics-checks.md).

## Запуск всех автотестов стенда

Тесты собирают временную базу сами. Для ручной работы создайте отдельный стенд командой `uv run sandbox/build_sandbox.py --out <новый-путь.duckdb>`.

```bash
cd /Users/bestmark1/Documents/AI_projects/ai-analytics-agent
uv run --python 3.13 --with sqlalchemy --with pytest --with duckdb --with sqlglot --with pyyaml --with numpy --with pandas --with openpyxl --with scipy --with tea-tasting pytest -q sandbox/test_starter_kit.py benchmark/test_*.py
```
