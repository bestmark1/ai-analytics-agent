# Blueprint аналитического агента (v1 → v3)

Финальная спецификация, объединяющая сильные решения всех пяти дней **AI Analytics Week** ([01](ai-analytics-week/01-introduction/notes.md) · [02](ai-analytics-week/02-llm-context/notes.md) · [03](ai-analytics-week/03-experiments-and-llms/notes.md) · [04](ai-analytics-week/04-modeling-and-ml/notes.md) · [05](ai-analytics-week/05-agentic-systems/notes.md)), внешний бенчмарк ([synthesis-and-benchmark.md](ai-analytics-week/synthesis-and-benchmark.md)) и все исправления из независимого ревью Gemini 4 Carbon ([carbon-review.md](ai-analytics-week/carbon-review.md)).

---

## 1. Главные архитектурные принципы

1. **Папка агента отдельно от рантайма (Л5).** Вся предметная логика живёт в текстовых контрактах (`AGENTS.md`, `SKILL.md`, `metrics.yaml`, `changelog.md`) и плоских CLI-скриптах. Рантайм (Codex / Antigravity / Herdr на старте; позже при необходимости `PydanticAI` / `LangGraph`) легко меняется без переписывания ядра.
2. **Один источник истины для знаний (исправление конфликта Л2 vs Л5).** Вместо двух параллельных каталогов (`INDEX.md + K*` и плоского `semantic_layer.yaml`) используется единый версионированный `metrics.yaml`: у каждой метрики явно заданы `version`, `valid_from`, `valid_to`, `grain`, `timezone`, `expected_enums` и канонический SQL. Если запрошенный период пересекает границу смены версии, preflight-скрипт жёстко останавливает сравнение (`VERSION_BOUNDARY`), пока человек не решит, пересчитывать ли прошлое по новой формуле.
3. **Разделение режимов управления (исправление смешения Л3/Л4 и Л5).**
   - *Свободный TAO-цикл* — только для исследования, диагностики и SQL-разбора (Л1, Л2, Л5).
   - *Жёсткий детерминированный конвейер* — для A/B-тестов (Л3: `validate → SRM → ITT-проверка → Welch/CUPED → пороги → текст LLM`) и для ML-поиска (Л4: внешний цикл с фиксированным бюджетом и закрытым holdout). Модель не должна произвольно дёргать стат-тесты или валидацию в свободном диалоге.
4. **Защита в коде на всех четырёх слоях (Л5 + фикс уязвимости DuckDB).**
   - `Input`: явные параметры периода `[start, end)` и целевой метрики.
   - `Action`: AST-валидация SQL через `sqlglot` (только `SELECT`, один statement, только таблицы из whitelist, запрет файловых/сетевых функций `read_csv*`, `read_parquet*`, `glob`, `httpfs`) + DuckDB `read_only=True` и `enable_external_access=false` + физическое отсутствие пишущих инструментов в v1.
   - `Result`: обрезка строк, проверка join fan-out (контроль размножения строк при `JOIN`), маркировка/экранирование подозрительных инструкций из текстовых полей до передачи модели.
   - `Output`: обязательная структура `Facts (с SQL evidence и версиями) / Hypotheses / Unknowns / Next check` + запрет выдавать событие из `changelog.md` за доказанную причину.
5. **Не писать руками то, что уже решено в профильном опенсорсе.**
   - Read-only AST SQL → `sqlglot`.
   - A/B-статистика (SRM, Welch, CUPED/CUPAC, дельта-метод + ratio, бутстрэп, мощность) → `e10v/tea-tasting`.
   - Синтетический контроль / геоэксперименты → `CausalPy` / `EconML`.
   - Контракты данных и масштабируемый семантический слой → `Pandera`/`Soda Core`, `dbt-mcp`, `Malloy` (защита от fan-out компилятором), `Lightdash` (AI Writeback PR).
   - Отчёты как код → `Evidence.dev` / `marimo`.
   - Evals & трейсинг при росте → `pytest` на старте, далее `Promptfoo` / `Inspect AI` / `Langfuse`.

---

## 2. Целевая схема контура v1 (исправленная)

```mermaid
flowchart LR
    U["Вопрос пользователя"] --> AGENT["Агент (Herdr / Antigravity / Codex)\nAGENTS.md + SKILL.md + metrics.yaml + changelog.md"]
    AGENT --> PRE["1. check_slice.py\n_watermarks, сэмплинг, пропуски,\nверсия метрики, новые enum, NULL"]
    PRE -->|FAIL| STOP["Жёсткий СТОП:\nUnknowns + Next check\n(расчёт запрещён)"]
    PRE -->|PASS| Q["2. query_ro.py\nsqlglot AST + DuckDB RO no-external\n+ fan-out check + evidence.jsonl"]
    Q --> SAN["3. Result Sanitizer\nлимит строк + экранирование\nинъекций в данных"]
    SAN --> AGENT
    AGENT --> OUT["4. Отчёт:\nFacts (SQL + версия) / Hypotheses\n/ Unknowns / Next check"]
```

---

## 3. Карта переноса лучших решений всех 5 лекций

Ни одна сильная методика из курса не потеряна — каждая закреплена за конкретным этапом и артефактом:

| Лекция | Самые сильные решения | Где живут в стартер-ките | Когда включать в код |
| --- | --- | --- | --- |
| **Л1 · Введение** | Старт от бизнес-решения; нелинейная физика узких мест `orders = min(Demand, Supply)`; разделение эталонных SQL и кейсов диагностики; поэтапный запрос недостающих данных; формат `Facts / Hypotheses / Unknowns / Next check`. | [templates/AGENTS.md](../templates/AGENTS.md), [templates/SKILL.md](../templates/SKILL.md) | **Уже в v1** |
| **Л2 · Контекст и DWH** | Версионирование формул метрик (`v1` vs `v2`); контроль свежести/полноты среза (`_watermarks`, `loaded_at_utc`); полуоткрытые интервалы `[start, end)`; защита от размножения сумм при `JOIN` платежей и возвратов; 6 категорий eval-задач. | [templates/metrics.yaml](../templates/metrics.yaml), [scripts/check_slice.py](../scripts/check_slice.py), [scripts/query_ro.py](../scripts/query_ro.py), [sandbox/test_starter_kit.py](../sandbox/test_starter_kit.py) | **Уже в v1** |
| **Л3 · Эксперименты** | Карточка эксперимента до старта; жёсткий инвариант `row_grain == unit_of_randomization` (фикс бага S5 с заказами вместо юзеров!); запрет post-treatment фильтрации (ITT); детерминированный расчёт SRM, Welch, CUPED, дельта-метода и двух порогов (польза + guardrail); учёт SUTVA и запрет добора выборки. | [templates/skills/ab-experiment.md](../templates/skills/ab-experiment.md), [scripts/run_ab.py](../scripts/run_ab.py) | **Реализовано (`scripts/run_ab.py` на `tea-tasting`)**, подключается по требованию проекта (для гео/квази — `CausalPy`) |
| **Л4 · Modeling & ML** | Временная доступность (`event_time` vs `available_at`); empirical Bayes shrinkage для малых счётчиков `(a + m·p) / (n + m)`; 3-уровневый контекст (`schema → profile → domain`); AST-DSL вместо `eval()`; тесты утечек (post-action и target encoding); кластерный бутстрэп по пользователям; LLM-судья с классом `unknown` и метриками `coverage/accuracy/unsupported`; контроль ложного перебора на валидации. | Shrinkage — в [templates/SKILL.md](../templates/SKILL.md); чек-лист — [templates/skills/ml-guardrails.md](../templates/skills/ml-guardrails.md); проверки — [scripts/check_ml.py](../scripts/check_ml.py) | **Реализовано (`scripts/check_ml.py`)**, подключается по требованию проекта (автономный ML-контур — поверх `WecoAI/aideml` / `weco-cli`) |
| **Л5 · Агентные системы** | Отделение папки агента от рантайма; слой знаний до критика (`40% → 100%`, дешевле и точнее); SQL `evidence` и JSONL-трейс; guardrails в коде на 4 слоях; правило `2–5 тулов → 1 агент`; CSV-handoff между ролями с проверкой `row_grain`; eval-гейт в CI и пополнение тестов из реальных сбоев (`97% → 88%`). | [scripts/query_ro.py](../scripts/query_ro.py), [scripts/check_slice.py](../scripts/check_slice.py), [sandbox/test_starter_kit.py](../sandbox/test_starter_kit.py) | Ядро — **уже в v1**; субагенты/критик/сервис — **только после упора в потолок v1** |

---

## 4. Дорожная карта подключения первого реального проекта

1. **Этап v1 (1–2 дня на реальных данных):**
   - Подготовить плоский слепок одного реального источника в DuckDB/Parquet + `_watermarks` (для API вроде Яндекс.Метрики/Вебмастера — выгружать сырые логи или фиксировать неаддитивность уников и лаг 48–72 ч прямо в `_watermarks`).
   - Заполнить 3–5 метрик в `metrics.yaml` и последние события в `changelog.md`.
   - Собрать 10 замороженных реальных вопросов + 3 «мины» в `pytest` (желательно из реальных прошлых ошибок агента).
   - 2–3 недели живой эксплуатации без усложнения архитектуры; каждый сбой в реальной работе добавлять в `pytest`.
2. **Этап v2 (по факту реальной потребности):**
   - Появились регулярные A/B-тесты → подключить `uv run --with tea-tasting` по протоколу [ab-experiment.md](../templates/skills/ab-experiment.md).
   - Инструментов стало 6+ или контекст раздувается → вынести тяжёлые выгрузки в отдельного `data_agent` с передачей данных через Parquet/CSV и обязательным контрактом `row_grain`.
   - Появилась команда и >20 метрик → подключить `dbt-mcp` / `Malloy` / `Evidence.dev` и перенести трейсы в `Langfuse` + CI-гейт в `Promptfoo`.
3. **Этап v3 (если нужен автономный фоновый мониторинг или ML):**
   - Обернуть те же `metrics.yaml` + `scripts/` в расписание/сервис (`PydanticAI` / `LangGraph` или cron-сентинель) с бюджетами `max_usd` и `approve()` на любые внешние действия.
   - Для задач прогнозирования/ранжирования — подключить ML-контур с жёсткими тестами утечек по [ml-guardrails.md](../templates/skills/ml-guardrails.md).
