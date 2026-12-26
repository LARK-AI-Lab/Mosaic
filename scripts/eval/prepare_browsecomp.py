import argparse
import base64
import csv
import hashlib
import io
import json
from itertools import cycle
from pathlib import Path
from urllib.request import urlopen

DATA_URL = "https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv"
NUM_QUESTIONS = 1266


def decode_field(value: str, canary: str) -> str:
    key = hashlib.sha256(canary.encode()).digest()
    data = base64.b64decode(value, validate=True)
    return bytes(a ^ b for a, b in zip(data, cycle(key))).decode()


def prepare(source: Path | None, output: Path) -> None:
    if source is None:
        with urlopen(DATA_URL, timeout=60) as response:
            raw = response.read()
    else:
        raw = source.read_bytes()

    records = []
    for index, row in enumerate(csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))):
        prompt = decode_field(row["problem"], row["canary"])
        label = decode_field(row["answer"], row["canary"])
        if not prompt.strip() or not label.strip():
            raise ValueError(f"Empty question or answer at index {index}")
        records.append(
            {
                "prompt": prompt,
                "label": label,
                "metadata": {"query_id": str(index), "dataset": "browsecomp", "problem_topic": row["problem_topic"]},
            }
        )

    if len(records) != NUM_QUESTIONS or len({row["prompt"] for row in records}) != NUM_QUESTIONS:
        raise ValueError(f"Expected {NUM_QUESTIONS} distinct BrowseComp questions")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for record in records:
            print(json.dumps(record, ensure_ascii=False), file=stream)
    print(f"Wrote {len(records)} questions to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare BrowseComp for Mosaic evaluation.")
    parser.add_argument("--input", type=Path, help="Local BrowseComp CSV. Downloads the official CSV if omitted.")
    parser.add_argument("--output", type=Path, default=Path("outputs/browsecomp/test.jsonl"))
    args = parser.parse_args()
    prepare(args.input, args.output)


if __name__ == "__main__":
    main()
