# Метрики и SQL

## Рабочие файлы

Контракт проекта хранится в `<project>/analytics/` вместе с `changelog.md`, `evals/test_analytics.py`, `reports/` и `.env.analytics.example`. Если папки проекта нет, создай отдельную папку `/Users/bestmark1/Documents/AI_projects/ai-analytics-agent/projects/<slug>/`. Источники, страны и коды добавляй в единственный `metrics.yaml`. Покажи изменения владельцу и дождись согласования перед записью.

Проверь, что правила `unique_keys`, `relationships` и `daily_reconciliation` покрывают нужные ключи, связи и суммы. Без них успешная проверка периода не подтверждает эти свойства. Повторный импорт или наличие событий также не доказывают полноту.

## Команды

Для CLI подставь имя проекта и путь к его контракту. Журнал, снимок, профиль и выгрузки оставляй вне Git.

```bash
scripts=/Users/bestmark1/Documents/AI_projects/ai-analytics-agent/scripts
state="$HOME/.local/state/ai-analytics-agent/<slug>"
metrics="<project>/analytics/metrics.yaml"
```

Для именованной метрики используй один вызов. Даты должны быть календарными, без времени. За 25 июля — 4 августа включительно передай границы 25 июля и 5 августа. Для полного месяца допустим `--month YYYY-MM` вместо двух дат.

```bash
uv run "$scripts/query_ro.py" --db "$state/snapshot.duckdb" --metrics "$metrics" \
  --metric "<metric_name>" --start YYYY-MM-DD --end YYYY-MM-DD \
  --evidence-log "$state/evidence.jsonl"
```

Сверь `preflight.period`, `preflight.metric_version`, единицы и результат. При отказе смотри `preflight.failures` и `code`. Журнал сохраняет и отказы. Для успешного SQL в журнале используются маскировка литералов и хеш.

Для самостоятельного расчёта сначала проверь период. Если метрика не определена, не подставляй другую ради PASS. Для конверсии нужны покупатели и посетители, для стоимости привлечения — расходы и новые покупатели. Сравни входы с `check_scopes.daily_sums`. Сверка дня не подтверждает распределение между каналами. Если проверка не предусмотрена контрактом, назови непроверенные входы и не утверждай полноту.

```bash
uv run "$scripts/check_slice.py" --db "$state/snapshot.duckdb" --metrics "$metrics" \
  --start YYYY-MM-DD --end YYYY-MM-DD
```

Только после PASS выполни проверяемый SELECT. Для запроса без соединения опусти `--base-table`.

```bash
uv run "$scripts/query_ro.py" --db "$state/snapshot.duckdb" --metrics "$metrics" \
  --sql "<SELECT ...>" --base-table "<base_table>" \
  --evidence-log "$state/evidence.jsonl"
```

Для разового разбора до создания контракта используй `--profile "$state/profile.json"` вместо `--metrics` по [режиму 0](data-setup.md). Для полного экспорта добавь `--out-csv` с локальным путём. Сохраняй защиту read-only SQL и отключённый внешний доступ DuckDB.

## Соединения

При аудите проверяй исходный SQL без добавления LIMIT или замены запроса. Для нового расчёта на связи 1:N сначала агрегируй присоединяемую таблицу до ключа базовой. В M:N при конфликтующих атрибутах запроси правило разрешения конфликта. Произвольное удаление совпадений искажает итог.

Проверь `fanout_warning` и `fanout_check_status`, даже если статус OK. При размножении строк укажи, какую таблицу нужно предварительно агрегировать. При непроверенном соединении запроси подтверждение уникальности ключа. Для INNER JOIN отдельно проверь, не потеряны ли строки без соответствий. Исправленный запрос не подтверждает корректность исходного.
