# BR-15 · Воспроизведение

Оригинал [протокола](br15.md) и [сценарии](br15_cases.py) зафиксированы манифестом. [Патч](br15.patch) относится только к временной копии 2c538f1. Он подключает новую выборку, задаёт два повтора, подставляет старый текст в режим 0 и расширяет список хешей. Основной запускатель проекта остаётся прежним.

Из корня проекта для нового опыта подготовьте **новый** каталог. Для сверки уже собранного опыта используйте сохранённую копию исходников в его каталоге и сразу переходите к проверке. Не меняйте старый манифест.

```sh
set -eo pipefail
out=$(mktemp -d "$HOME/.local/state/ai-analytics-agent/br15.XXXXXXXX")
mkdir "$out/source"
git archive 2c538f1 benchmark scripts skill templates | tar -xf - -C "$out/source"
git show 2273918:skill/SKILL.md > "$out/source/benchmark/previous.md"
cp benchmark/br15_cases.py benchmark/br15.md "$out/source/benchmark/"
(cd "$out/source" && git apply --unidiff-zero -) < benchmark/br15.patch
cd "$out/source/benchmark"
uv run --offline --python 3.13 - <<'PY'
# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb", "sqlglot"]
# ///
from pathlib import Path
from tempfile import TemporaryDirectory
import br15_cases, astra, astra_batch

with TemporaryDirectory() as tmp:
    br15_cases.verify(Path(tmp))
root = Path.cwd().parents[1]
astra.freeze(root, "main")
assert len(set(astra.slots("main"))) == 48
astra_batch.run(root, 24, workers=3)
if len(astra_batch.verify(root / "main")) == 48:
    astra_batch.blind(root)
PY
```

Для проверки сохранённых попыток из каталога source/benchmark выполните `uv run --offline --python 3.13 astra_batch.py ../.. --verify-only`. До разметки открывайте только main/blind.jsonl. После проверки объяснений и трасс сохраните четыре логических поля по правилам BR-11, id и sha256 строки. Загрузите их через `--labels`. Для расчёта по каждой строке используйте `br11_report.assess` с соответствующим заданием из br15_cases.CASES. Трёхрежимный агрегатор BR-11 к этому запуску неприменим.
