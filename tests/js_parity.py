"""Compare browser and Python predictions on examples and optionally the full holdout.

Run python tests/js_parity.py [--data data/CoDiet-Gold-public.zip] with Node on PATH.
The raw paragraphs go to Node through a pipe. No text or predictions are saved.
"""

import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from section_model import SectionClassifier, tokenize
from train import (
    Deduplicator, METRICS_PATH, MIN_CHARS, MIN_TOKENS, SECTION_LABELS,
    ZIP_SHA256, paper_split, read_examples,
)

RUNNER = """
const {predict} = require("./web/inference.js");
const model = require("./models/section.json");
const texts = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(texts.map(text => predict(model, text))));
"""


def validation_rows(data):
    """Reproduce the training exclusions while retaining original validation text."""
    if hashlib.sha256(data.read_bytes()).hexdigest() != ZIP_SHA256:
        raise ValueError("Expected the original CoDiet-Gold-public.zip v1.0")
    with ZipFile(data) as archive:
        paths = {Path(n).stem: n for n in archive.namelist()
                 if re.fullmatch(r"CoDiet-Gold-public/PMC[0-9]+\.json", n)}
        training, validation = paper_split(paths)
        dedup = Deduplicator()
        read_examples(archive, paths, training, dedup)
        for paper in validation:
            doc, = json.loads(archive.read(paths[paper]))["documents"]
            for passage in doc["passages"]:
                label = SECTION_LABELS.get(passage["infons"].get("iao_name_0"))
                text = (passage.get("text") or "").strip()
                if not label or len(text) < MIN_CHARS:
                    continue
                words = tokenize(text)
                if len(words) >= MIN_TOKENS and dedup.keep(words):
                    yield text, label


def check(expected, actual, path):
    """Require exact labels, counts, keys and word order. Only scores may differ."""
    if isinstance(expected, dict) and isinstance(actual, dict) and expected.keys() == actual.keys():
        for key, value in expected.items():
            check(value, actual[key], f"{path}.{key}")
    elif isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        for i, value in enumerate(expected):
            check(value, actual[i], f"{path}[{i}]")
    elif isinstance(expected, float) and type(actual) in (float, int):
        # Allow one unit in the third decimal, plus machine rounding at the boundary.
        if not isclose(expected, actual, rel_tol=0, abs_tol=0.00100000001):
            raise AssertionError(f"Score mismatch at {path}: {expected} vs {actual}")
    elif type(expected) is not type(actual) or expected != actual:
        raise AssertionError(f"Mismatch at {path}")


def compare(texts, node):
    classifier = SectionClassifier.load()
    response = subprocess.run([node, "-e", RUNNER], cwd=ROOT, check=True,
                              input=json.dumps(texts).encode(), stdout=subprocess.PIPE)
    actual = json.loads(response.stdout)
    if len(actual) != len(texts):
        raise AssertionError("Node returned the wrong number of predictions")
    for i, text in enumerate(texts):
        check(classifier.predict(text), actual[i], f"passage {i + 1}")
    print(f"Matched {len(texts)} passages including margins and word contributions.")
    return [row["label"] for row in actual]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", default="node", help="Node.js executable")
    parser.add_argument("--data", type=Path, help="Path to CoDiet-Gold-public.zip")
    args = parser.parse_args()
    compare([
        "",
        "Introduction METHODS materials Results Discussion 123",
        "Participants provided written informed consent and completed a questionnaire.",
        "Adults, ADULTS, adults.\r\nChildren aged 8–12 years.",
        "β-carotene was higher in the intervention group (p < 0.05).",
        "These findings may reflect residual confounding.",
        "constructor xyzxyzxyz",
    ], args.node)
    if args.data:
        report = json.loads(METRICS_PATH.read_bytes())
        texts, labels = zip(*validation_rows(args.data))
        if len(texts) != report["validation"]["passages"]:
            raise AssertionError("Validation size differs from the published report")
        guesses = compare(texts, args.node)
        correct = sum(pred == ref for pred, ref in zip(guesses, labels))
        if correct != report["multinomial_nb"]["correct"]:
            raise AssertionError("Correct count differs from the published report")
        print(f"Reproduced {correct} agreements with source section labels.")


if __name__ == "__main__":
    main()
