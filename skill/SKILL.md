---
name: ai-analytics-agent
description: |
  Подключение, онбординг и работа аналитического агента поверх любых данных проекта
  (CSV, TSV, Excel .xlsx, JSON, Parquet, SQLite, DuckDB, read-only PostgreSQL, MySQL, ClickHouse):
  автопрофилирование и поиск «мин», версионированный metrics.yaml, жёсткий preflight-стоп,
  защищённый read-only SQL (sqlglot + DuckDB RO), диагностика просадок, A/B-тесты (tea-tasting)
  и ML-проверки антиутечек.
  Triggers: подключи аналитику, подключи аналитического агента, построй аналитику,
  вот данные давай строить систему, диагностика метрик, проверь отчёт, почему просела метрика,
  проверь A/B тест, разбери выгрузку, analytics agent, metrics.yaml.
---

# ai-analytics-agent

Универсальный аналитический скилл (синтез AI Analytics Week 1–5 + Dark Factory инварианты).
Скрипты живут в `/Users/bestmark1/Documents/AI_projects/ai-analytics-agent/scripts/` и запускаются через `uv run`.

## Изоляция данных и раскладка файлов
Данные разных проектов и клиентов **никогда не смешиваются**:
- Если у текущего проекта есть репозиторий/папка → контракты создаются в `<project>/analytics/`:
  `metrics.yaml`, `changelog.md`, `evals/test_analytics.py`, `reports/`, `.env.analytics.example`.
- Если у проекта нет своей папки → создай изолированную папку `/Users/bestmark1/Documents/AI_projects/ai-analytics-agent/projects/<slug>/`.
- Тяжёлые рабочие файлы и логи **всегда вне git**:
  `~/.local/state/ai-analytics-agent/<slug>/` (`snapshot.duckdb`, `profile.json`, `evidence.jsonl`).
- Обезличенные уроки и найденные типы ловушек (без имён клиентов и цифр) сохраняй через `herdr-memory`.

---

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

---

## Режим 2 · Диагностика, проверка отчёта и расчёт метрик

1. **Начни с бизнес-решения и узкого места** (`output = min(Demand, Supply)` — не предлагай стимулировать спрос при дефиците мощности). Для многошаговых расследований разбивай работу на проверяемые шаги с промежуточными артефактами (`profile.json`, табличные срезы `--out-csv`) и коротким чекпоинтом плана до тяжёлых расчётов, чтобы методологию можно было скорректировать на одном шаге без перезапуска всего анализа.
2. **Расчёт именованной метрики.** Найди ключ в `metrics.yaml` и передай исходный период одной команде.
   ```bash
   uv run /Users/bestmark1/Documents/AI_projects/ai-analytics-agent/scripts/query_ro.py \
     --db ~/.local/state/ai-analytics-agent/<slug>/snapshot.duckdb \
     --metrics <project>/analytics/metrics.yaml \
     --metric <metric_name> --start YYYY-MM-DD --end YYYY-MM-DD \
     --evidence-log ~/.local/state/ai-analytics-agent/<slug>/evidence.jsonl
   ```
   - `--start` включает дату, `--end` исключает её. Для «с 25 июля по 4 августа включительно» передай 25 июля и 5 августа. Для полного месяца можно передать `--month YYYY-MM` вместо двух дат.
   - Команда проверяет период и выполняет SQL выбранной версии из `metrics.yaml` после `PASS`. При `OK` проверь наличие конечного числового значения в `rows` и границы из `preflight.period`. При NULL или пустом результате остановись без числа. Ноль допустим только при подтверждении.
   - **Стоп при `BLOCKED`.** Заверши текущий запрос без числа, включая приблизительную оценку. Сообщи точную причину из `preflight.failures` или `code` и предложи следующий шаг. Запуск с другим периодом или определением метрики требует нового запроса пользователя.
   - Для отчётов согласуй unique_keys, relationships и daily_reconciliation. Без этих правил старый YAML не проверяет уникальность, потерю связей и сверку сумм. Оценка по событиям и повторный импорт не доказывают полноту. В журнале именованных метрик сохраняются также отказы, успешный SQL представлен с маскировкой литералов и хешем.
   - **AI Writeback.** Обновляй `metrics.yaml` только после «ок» пользователя.
   - **Один источник правды:** один проект = один `metrics.yaml`. Не создавай параллельные `metrics_*.yaml` без явной просьбы пользователя — новые источники, страны и коды оформляй через diff (AI Writeback) в основной `metrics.yaml` после подтверждения.
3. **Разведочный SQL и аудит готового запроса.**
   - **Аудит готового не-A/B SQL с `JOIN`:** передай **исходный SQL без изменений** в `query_ro.py --sql "<исходный SQL>" --base-table <базовая_таблица>`. Не упрощай проверяемый SQL через `LIMIT` и не вызывай `run_ab.py`, если вопрос не про A/B-эксперимент.
   - **Стоп при `JOIN_FANOUT` или `JOIN_FANOUT_UNVERIFIED`.** Даже если SQL вернул строки, не выдавай итог. Сохрани точный код предупреждения. При размножении строк укажи таблицу для предварительной агрегации, при непроверенном JOIN запроси подтверждение уникальности ключей.
   - При обязательной остановке проверь весь ответ, включая пояснение и промежуточные сообщения. Не раскрывай неподтверждённый итог даже как предварительную оценку. Можно назвать даты, код и причину отказа. Если A/B-проверка не разрешила запуск, не рекомендуй его даже при положительном эффекте.
   - Для составного показателя сначала перечисли входы формулы и исходный период. До SQL вызови `check_slice` без `metric`, если готового определения нет. Проверь границы [start, end) и `check_scopes.daily_sums`. Для конверсии нужны покупатели и посетители, для стоимости покупателя — расходы и покупатели. Не подставляй чужую метрику для получения `PASS`. Сверка за день не подтверждает распределение между каналами. Если обязательный контроль отсутствует или расходится, остановись без числа, в том числе в пояснении. Укажи, чего не хватает. Если контроль не предусмотрен, явно назови непроверенные входы и не утверждай полноту данных.
   - **Разведочный SQL по срезу данных:** если вывод зависит от периода данных, сначала проверь исходный диапазон через `check_slice.py --db <snapshot> --metrics <metrics.yaml> --start YYYY-MM-DD --end YYYY-MM-DD` и продолжай только после `PASS`. Выполняй SQL через `query_ro.py`:
   ```bash
   uv run /Users/bestmark1/Documents/AI_projects/ai-analytics-agent/scripts/query_ro.py \
     --db ~/.local/state/ai-analytics-agent/<slug>/snapshot.duckdb \
     --metrics <project>/analytics/metrics.yaml \
     --sql "<SELECT ...>" \
     --base-table <base_table_if_joining> \
     --evidence-log ~/.local/state/ai-analytics-agent/<slug>/evidence.jsonl
   ```
   - Защищает через `sqlglot` AST, DuckDB `READ_ONLY` + `enable_external_access=false`, детекцию `JOIN_FANOUT` (включая селективный `INNER JOIN`, `WHERE`, агрегации и `LIMIT`) и санитизацию prompt injection в строках. До создания `metrics.yaml` можно передавать `--profile profile.json` вместо `--metrics`, а для полного табличного экспорта — `--out-csv <path>`.
   - Перед `JOIN` таблиц `1:N` предварительно агрегируй присоединяемую таблицу до ключа базовой (а для `M:N` при конфликтующих атрибутах не дедуплицируй произвольно без правила — фиксируй конфликт в `Unknowns`). Для малых сегментов показывай исходные числитель, знаменатель и долю. Сглаживание empirical Bayes `(a + m*p)/(n + m)` допустимо для сравнения долей в сопоставимых группах, если обоснованы общая доля `p` и вес `m`. Покажи оба значения рядом и поясни выбор параметров. Без обоснования оставь исходные данные и укажи неопределённость.
4. **Проверь `changelog.md` и триангулируй гипотезу**, но **никогда не выдавай совпадение по дате за доказанную причинность**. При разборе просадки проверяй главную гипотезу с нескольких сторон: (а) подтверди в данных сам факт изменения предполагаемого фактора, (б) проверь контрольный сегмент/регион, где фактора не было (placebo-проверка), (в) если возможно — сегмент с противоположным направлением сдвига, (г) сверь с историческим прецедентом.
   - Для одной популяции и периода задай единицы, числители и знаменатели. U — пользователи, B — уникальные покупатели, O — заказы, R — выручка в валюте отчёта. Сверь R до округления по формуле `U × (B/U) × (O/B) × (R/O)`. Здесь O/B — частота, R/O — средний чек. При заказах на пользователя используй `U × (O/U) × (R/O)`. При нулевом знаменателе доля не определена, покажи исходные суммы.
   - Для общей конверсии у общих групп считай изменение доли × исходную конверсию и текущую долю × изменение конверсии. Добавь взвешенную конверсию новых групп и вычти исходную у ушедших. Сверь сумму вкладов с общей разницей до округления. Покажи необъяснённый остаток и ограничь вывод объяснённой частью.
   - Раздели вклад объёма, структуры трафика и изменений внутри сегментов. Для конверсии сравни периоды при фиксированных долях сегментов базового периода и проверь парадокс Симпсона. Объём сам по себе меняет число покупок, при неизменных долях и конверсиях общая конверсия сохраняется. Отдельно покажи новые и исчезнувшие группы, сверь сумму вкладов с общей разницей.
   - Если вывод зависит от спорного допущения, пересчитай при других обоснованных вариантах обработки выбросов или пропусков в том же периоде. Приведи диапазон результатов и скажи, меняется ли решение. Если проверка невозможна, зафиксируй ограничение. Не меняй утверждённую формулу и не обходи BLOCKED.
5. **Двухслойный результат:**
   - Если задан формат ответа, соблюдай его и помести обоснование в предусмотренное поле. В обычном чате используй 4 блока: **Facts** (числа, `[start, end)`, часовой пояс, версия метрики, SQL evidence) / **Hypotheses** (с альтернативами) / **Unknowns** / **Next check**.
   - Полную воспроизводимую версию (таблицы, SQL, ограничения) сохраняй в `<project>/analytics/reports/YYYY-MM-DD-<topic>.md` (для разовых одношаговых справок файл можно не создавать).

---

## Режим 3 · A/B-эксперименты (подключается по требованию)
Прочитай `references/ab-experiment.md`. Все расчёты запускай строго через детерминированный скрипт на базе `e10v/tea-tasting`:
```bash
uv run /Users/bestmark1/Documents/AI_projects/ai-analytics-agent/scripts/run_ab.py \
  --db ~/.local/state/ai-analytics-agent/<slug>/snapshot.duckdb \
  --metrics <project>/analytics/metrics.yaml \
  --sql "<SELECT user_id, variant, assigned_at, observed_until, COALESCE(metric, 0) ...>" \
  --window-days <days> --itt-registry-table experiment_assignments \
  --primary-metric <col> --primary-direction higher_is_better --business-floor <floor> \
  --guardrail-col <g_col> --guardrail-direction upper_is_bad --guardrail-limit <limit>
```
Скрипт жёстко блокирует `UNIT_GRAIN_VIOLATION` (заказы вместо юзеров), `NULL_IN_METRIC` (незаполненные нули после `LEFT JOIN`), `SAMPLED_DATA`, `UNEXPECTED_VARIANT` и `ITT_VIOLATION` (по точным парам `(unit_id, variant)` против реестра; если реестр нужно отфильтровать, например `WHERE NOT is_test`, используй `--itt-registry-sql`, а для `--csv` — `--itt-registry-csv`), проверяет SRM (`p < 0,001`), учитывает направления метрик (`effect = treatment - control`; для `lower_is_better` `--business-floor <= 0`, для `higher_is_better` `--business-floor >= 0`; guardrail `upper_is_bad`/`lower_is_bad`) и выдаёт `decision.launch = true` только при **одновременно** пройденных SRM, `itt_verified`, `business_floor`, `guardrail` и `window_complete`. Задай окно до просмотра результатов. Для каждой единицы нужны время назначения `assigned_at` и подтверждённая граница полноты `observed_until` в UTC.

В реестре нужна одна строка на участника с ID, вариантом, assigned_at и полями `<метрика>_closed_at` для основной и защитной метрик, числителя и знаменателя ratio, если они используются. Для amount и bad это amount_closed_at и bad_closed_at. Получай их из подтверждений поставщиков. Скрипт сравнивает назначение в UTC и требует, чтобы observed_until не превышал ни одной границы. Реестр только с ID и вариантом допускает диагностику без запуска. В Python передай DataFrame как registry.

## Режим 4 · ML-проверки (подключается по требованию)
Прочитай `references/ml-guardrails.md`. Для отложенного ответа обязательна label_ready_at. Для мгновенного явно передай --label-ready-col timestamp.
```bash
uv run /Users/bestmark1/Documents/AI_projects/ai-analytics-agent/scripts/check_ml.py split-leaks ...
uv run /Users/bestmark1/Documents/AI_projects/ai-analytics-agent/scripts/check_ml.py validate-dsl ...
uv run /Users/bestmark1/Documents/AI_projects/ai-analytics-agent/scripts/check_ml.py cluster-bootstrap ...
uv run /Users/bestmark1/Documents/AI_projects/ai-analytics-agent/scripts/check_ml.py judge-eval ...
```

## Независимый критик и память уроков (Dark Factory)
- **Когда звать независимого критика (чистый контекст):** перед выдачей важного/клиентского отчёта, перед решением о запуске A/B-теста и перед значимой правкой `metrics.yaml`. Критик сверяет SQL `evidence`, единицу анализа (`row_grain`), альтернативные гипотезы и отсутствие ложной причинности.
- **Память уроков:** если на проекте поймана новая системная ловушка, запиши **обезличенный** паттерн в `herdr-memory` (без названий клиентов, доменов и чисел).
