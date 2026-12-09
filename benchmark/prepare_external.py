# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///
"""Download the pinned public AgenticDataBench pilot inputs and references."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import urlopen

CODE_REVISION = "e81dda8eb311fe5746b21248d9cf1be980ab55d4"
DATA_REVISION = "3b0ac3fde63fd615de92bf70c1dd93b73f92d92f"
SOURCE = f"https://raw.githubusercontent.com/AgenticDataBench/AgenticDataBench/{CODE_REVISION}"
DATA = f"https://huggingface.co/datasets/shawnzzzh/AgenticDataBench/resolve/{DATA_REVISION}"
SELECTED = (
    "agriculture_10", "agriculture_12", "energy_09", "real_estate_01", "real_estate_06",
    "real_estate_07", "social_network_10", "social_network_24", "social_network_25", "strategy_2",
)


def fetch(url, limit):
    try:
        with urlopen(url, timeout=40) as response:
            payload = response.read(limit + 1)
    except URLError as error:
        raise RuntimeError(f"Unable to download {url}: {error.reason}") from error
    if not payload or len(payload) > limit:
        raise ValueError(f"Empty or oversized public input at {url}")
    return payload


def download(url, path, limit):
    data = fetch(url, limit)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def relative_csv(value):
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or path.suffix.casefold() != ".csv":
        raise ValueError(f"Invalid CSV path in selected upstream task: {value!r}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    catalog = fetch(SOURCE + "/testbed/tasks/dev.jsonl", 1_000_000)
    tasks = {task["id"]: task for line in catalog.splitlines() if line.strip() for task in [json.loads(line)]}
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest, downloads = [], {}
    for task_id in SELECTED:
        task = tasks[task_id]
        gold_name, = task["gold_file_name"]
        inputs = [PurePosixPath("datasets", task["domain"]) / relative_csv(file)
                  for file in task["data_sources"]]
        reference = PurePosixPath("references", task_id) / relative_csv(gold_name)
        gold_url = f"{SOURCE}/testbed/gold/{task_id}/{quote(gold_name)}"
        downloads[str(reference)] = (gold_url, 30_000)
        for item in inputs:
            downloads[str(item)] = (f"{DATA}/{quote(str(item))}?download=true", 50_000_000)
        manifest.append({"id": task_id, "question": task["question"], "inputs": list(map(str, inputs)),
                         "reference": str(reference), "official_evaluation": task["eval_func"]})
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {path: pool.submit(download, url, args.out / path, limit)
                   for path, (url, limit) in downloads.items()}
        hashes = {path: job.result() for path, job in futures.items()}
    for case in manifest:
        with (args.out / case["reference"]).open(encoding="utf-8-sig", newline="") as handle:
            gold = csv.reader(handle)
            if not next(gold, None) or not next(gold, None):
                raise ValueError(f"Missing reference rows for {case['id']}")
    record = {"code_revision": CODE_REVISION, "data_revision": DATA_REVISION,
              "sha256": hashes, "cases": manifest}
    (args.out / "manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(manifest)} external tasks prepared, {len(downloads)} checked files.")


if __name__ == "__main__":
    main()
