# AI Analytics Agent — Global Skill & Toolkit

Универсальный аналитический агент и набор детерминированных `uv run`-инструментов, собранный по итогам пяти дней курса **AI Analytics Week (ШАД / Яндекс, 2026)**, внешнего бенчмарка GitHub/индустрии, ревью Gemini 4 Carbon и принципов Dark Factory.

[Основной скилл](skill/SKILL.md) содержит общие правила проверки данных, обработки дат и остановки при ошибке. При разборе готового результата A/B используется краткая проверка в основном файле. Для проектирования и настройки эксперимента нужен полный протокол. По задаче скилл подключает [импорт](skill/references/data-setup.md), [расчёты и SQL](skill/references/metrics-sql.md), [диагностику](skill/references/diagnostics.md), [A/B](templates/skills/ab-experiment.md) или [ML](templates/skills/ml-guardrails.md). При установке сохраняйте каталог `references` и цели его символьных ссылок.

В [BR-29](benchmark/br29-results.md) основная редакция прошла 5/6 строгих проверок на Astra Medium. Все три новые формулы приняты и верно посчитаны на скрытых строках. В одном ответе по готовой формуле нарушен формат JSON-поля.

В [BR-28](benchmark/br28-results.md) типовые ML-проверки выполняются без загрузки справочника. Для проектирования и генерации формул скилл открывает справочник с примером, проверенным через `validate-dsl`.

В [BR-27](benchmark/br27-results.md) краткая версия открыла ML-справочник в 4/4 сложных и 0/2 типовых задач. Обе версии получили 6/6 по протоколу, но часть примеров формул несовместима с текущим валидатором.

В [BR-26](benchmark/br26-results.md) все три режима решили 9/9 задач. Экспериментальное правило для ML снизило расход без кэшированного входа на 36,1% относительно основной версии. В BR-28 правило перенесено в основной скилл с уточнением команд и порядка проверки формул.

В [BR-25](benchmark/br25-results.md) Astra Medium самостоятельно выбрала проверки и решила 10/10 задач в обоих режимах. При явном правиле остановки обе версии вернули 7/7 обязательных stop. Расход без кэшированного входа со скиллом выше в 2,29 раза.

В [BR-24](benchmark/br24-results.md) Astra Medium решила 14/14 ML-задач в обоих режимах с заранее выбранной командой. Со скиллом потребовалось в 4,1 раза больше токенов без кэшированного входа.

В [BR-23](benchmark/br23-results.md) обновлённая инструкция прошла 5/5 проверок. На трёх сопоставимых A/B-задачах расход токенов без кэшированного входа снизился на 48,7%.

В [BR-22](benchmark/br22-results.md) собранная редакция прошла 12/12 заданий. Расход токенов без кэшированного входа оказался на 20,7% ниже, чем в предыдущем прогоне полной версии. Условия доступа к справочникам различались. Результаты [BR-20](benchmark/br20-results.md) и [BR-21](benchmark/br21-results.md) относятся к отдельной короткой инструкции v2 и прежнему полному тексту. [BR-15](benchmark/br15-results.md) измерял сокращение предыдущей редакции без загрузки справочников.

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
│   └── references/                    # Импорт, SQL, диагностика, BLUEPRINT, A/B и ML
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
