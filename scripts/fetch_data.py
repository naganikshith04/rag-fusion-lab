"""Download BEIR SciFact into data/ (untracked) and sample the 60 evaluation questions.

The repo ships only this script and the sampled question ids; no corpus text is redistributed.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from ragfusion.data import DataError, load_beir, sample_questions, verify_layout, write_questions  # noqa: E402

BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
DATASETS = ("scifact", "nfcorpus")


def safe_extract(zip_path: Path, dest: Path) -> None:
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            target = (dest / member).resolve()
            if dest not in target.parents and target != dest:
                raise DataError(f"unsafe path in archive: {member}")
        zf.extractall(dest)


def fetch(name: str, data_dir: Path) -> Path:
    if name not in DATASETS:
        raise DataError(f"unknown dataset {name}")
    target = data_dir / name
    if (target / "corpus.jsonl").is_file():
        return target
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / f"{name}.zip"
    print(f"downloading {name} ...")
    with urllib.request.urlopen(f"{BASE_URL}/{name}.zip", timeout=120) as resp, archive.open("wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    safe_extract(archive, data_dir)
    archive.unlink()
    return verify_layout(target)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--dev", type=int, default=20)
    ap.add_argument("--nfcorpus", action="store_true", help="also fetch NFCorpus (distractor pooling)")
    ap.add_argument("--out", default=str(ROOT / "eval" / "questions.json"))
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    try:
        root = fetch("scifact", data_dir)
        if args.nfcorpus:
            fetch("nfcorpus", data_dir)
        docs, queries, qrels = load_beir(root)
    except DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    questions = sample_questions(queries, qrels, n=args.n, dev_n=args.dev, seed=args.seed)
    write_questions(args.out, questions, args.seed)
    print(f"{len(docs)} documents; wrote {len(questions)} questions to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
