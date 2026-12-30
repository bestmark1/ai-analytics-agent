# Загрузка данных и подключение проекта

## Режим 0 · Разовый разбор выгрузки (без интервью и `metrics.yaml`)

Используй для одноразового анализа статических файлов (`разбери выгрузку`, ad-hoc отчёт, расчёт итоговой таблицы без долгосрочного проекта):
1. Сними слепок и `profile.json` (**всегда выводи `--out-db` и `--out-profile` вне `--input-dir`**):
   ```bash
   uv run /Users/bestmark1/Documents/AI_projects/ai-analytics-agent/scripts/ingest_and_profile.py \
     --input-dir <папка_данных> \
     --out-db ~/.local/state/ai-analytics-agent/<slug>/snapshot.duckdb \
     --out-profile ~/.local/state/ai-analytics-agent/<slug>/profile.json \
     --source-name <slug>
   ```
   (Либо `--files ...`; для нестандартных CSV передай `--encoding cp1251|gbk` и/или `--sep ";"`.)
2. Прочитай `profile.json` и сопроводительную документацию (`.md`, JSON-справочники): проверь `detected_traps` (`DIRTY_COLUMN_NAME`, `DIRTY_STRING_WHITESPACE`, `NUMERIC_STRING_WITH_SENTINELS`, `FORMATTED_NUMERIC_STRING`, `DUPLICATE_PRIMARY_KEY`), ключи соединений (уникальность, пробелы, регистр), `NULL` (строковые категории `"None"`/`"NA"` не стираются в `NULL`), вложенные массивы (`is_nested: true` и `empty_list_count` — в JSON пустой список `[]` часто играет роль wildcard, фильтруй через `len(col) = 0 OR list_contains(col, val)`), единицы измерения и строки-итоги (`US-TOTAL`, `Total`). Не додумывай недокументированные правила (например, приоритет/first-match при пересечении тарифов или произвольную дедупликацию конфликтующих меток по `rowid`) — сверяй с текстом правил и фиксируй неоднозначности в `Unknowns`.
3. Считай и выгружай через `query_ro.py --db snapshot.duckdb --profile profile.json --sql "..." --base-table <базовая_таблица> [--out-csv result.csv]`:
   - `--profile profile.json` задаёт `allowed_tables` без создания `metrics.yaml`.
   - `--base-table` (таблица, чья гранулярность совпадает с гранулярностью ответа) ловит `JOIN_FANOUT` в верхнеуровневых и CTE-запросах (сравнивая число соединённых строк с уникальными `rowid`, не давая ложных тревог на `COUNT(DISTINCT)`/`QUALIFY`); при `JOIN_FANOUT_UNVERIFIED` проверь уникальность ключа отдельным `COUNT(*)` vs `COUNT(DISTINCT key)`.
   - Никогда не выбирай сырые PII (`email`, `phone`, `passport`, ФИО) в контекст облачной LLM — работай через агрегаты и ID (`query_ro.py` дополнительно маскирует PII-колонки и найденные email/телефоны, включая числовые телефоны и `passport`/`token`).
   - `--out-csv` экспортирует все санитизированные строки проверенного read-only SQL в UTF-8 CSV (`\n`, превью до 5 строк в stdout); при `JOIN_FANOUT` или `JOIN_FANOUT_UNVERIFIED` с `--base-table` экспорт блокируется (`BLOCKED`, файл на диск не пишется). Если дальше нужны статистика/регрессия/ML в Python (`scipy`, `sklearn`), передавай туда проверенный CSV из `--out-csv` и сохраняй нужную гранулярность наблюдений (не схлопывай панель `(entity, year)` до `entity`, если показатели заданы по годам).

---

## Режим 1 · Онбординг нового проекта (когда пользователь приносит описание и данные)

1. **Определи `<slug>` и источник данных.**
   - Локальные файлы (`CSV`, `TSV`, `Excel`, `JSON/JSONL`, `Parquet`, `SQLite`, `DuckDB`) → передай их в `ingest_and_profile.py`.
   - Серверная БД (`PostgreSQL`, `MySQL`, `ClickHouse`) → **никогда не проси пароль в чат**. Создай `<project>/analytics/.env.analytics.example` с `ANALYTICS_DB_URL=postgresql://readonly_user:pass@host:5432/db`, добавь `.env.analytics` в `.gitignore`, попроси пользователя локально заполнить `.env.analytics`, и только потом запускай `ingest_and_profile.py --env-file ...`.
2. **Сними слепок и паспорт данных:**
   ```bash
   uv run /Users/bestmark1/Documents/AI_projects/ai-analytics-agent/scripts/ingest_and_profile.py \
     --files <файлы> \
     --out-db ~/.local/state/ai-analytics-agent/<slug>/snapshot.duckdb \
     --out-profile ~/.local/state/ai-analytics-agent/<slug>/profile.json \
     --source-name <slug>
   ```
   (Если CSV в нестандартной кодировке или с `;` — передай `--encoding cp1251|gbk` и/или `--sep ";"` явно. Для серверной БД: `--env-file <project>/analytics/.env.analytics --tables <таблицы> --row-limit 200000`.)
3. **Изучи `profile.json` и проведи короткое адаптивное интервью (строго по 2–3 вопроса за раунд!).**
   - Вопросы опираются на реальные факты из `profile.json`:
     - Какое бизнес-решение принимается по отчётам и какие 3–5 главных метрик считаем?
     - По каждой найденной «мине» из `detected_traps` (неполный последний день, `enum`-статусы, сдвиг timestamp, дубли ключей, тестовые аккаунты) — зафиксируй правило.
     - Нужны ли в этом проекте дополнительные модули: **A/B-эксперименты** (`run_ab.py`) и/или **ML-проверки** (`check_ml.py`)?
4. **Собери артефакты и получи подтверждение:**
   - Сгенерируй `metrics.yaml` (версионированный, с `allowed_tables`, `expected_enums`, `non_null_keys`, `date_continuity`), `changelog.md` и `evals/test_analytics.py` (эталонные проверки + минимум 3 мутационные «мины»: неполный день, новый статус `enum`, блокировка небезопасного SQL / join fan-out).
   - У каждой метрики укажи `base_table` — физическую таблицу, чьи строки нельзя размножать при JOIN. Все таблицы SQL выбранной версии, включая CTE, проверяются по `_watermarks.table_dates`. В `data_checks.static_tables` включай только подтверждённые статические справочники. Базовая таблица всегда требует даты. Отсутствие даты, отставание таблицы, `JOIN_FANOUT` или `JOIN_FANOUT_UNVERIFIED` блокируют число.
   - Покажи `metrics.yaml` пользователю, дождись «ок», прогони `pytest` и зафиксируй зелёный гейт.
