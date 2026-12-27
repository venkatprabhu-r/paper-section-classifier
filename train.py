"""Train and validate on the 450 papers in CoDiet-Gold-public.zip v1.0.

Source: A. Lain and J. Posma, CoDiet corpus, https://doi.org/10.5281/zenodo.17610205.
This project uses article section metadata as proxy labels, not human section
classifications of individual paragraphs. The private corpus is not used.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import log
from pathlib import Path
import random
import re
from zipfile import ZipFile

from section_model import LABELS, MODEL_PATH, SectionClassifier, tokenize

ZIP_SHA256 = "7f78355c42c6ce45f6ef575921477dda092052520a0495e55452c01bdfdbfa58"
METRICS_PATH = Path(__file__).resolve().parent / "reports" / "metrics.json"
SEED = 20261214
N_VALIDATION = 45
MIN_CHARS, MIN_TOKENS, MIN_PAPERS = 220, 25, 10
SECTION_LABELS = {
    "introduction section": "Introduction",
    "methods section": "Methods",
    "materials section": "Methods",
    "results section": "Results",
    "discussion section": "Discussion",
}


def paper_split(ids):
    """Assign complete papers to one split, independent of archive order."""
    order = sorted(ids)
    if len(order) != 450 or len(set(order)) != 450:
        raise ValueError("Expected 450 unique article IDs in the public corpus")
    random.Random(SEED).shuffle(order)
    return sorted(order[N_VALIDATION:]), sorted(order[:N_VALIDATION])


def shingles(words):
    """Contiguous five-word sequences, ignoring repeated occurrences."""
    return set(zip(words, words[1:], words[2:], words[3:], words[4:]))


class Deduplicator:
    """Drop passages with five-word shingle Jaccard similarity >= 0.80.

    Training is processed first, so validation can never change training.
    Two sets meeting the threshold must share a shingle in their sorted
    prefixes of length floor(n/5)+1. An inverted index narrows the search,
    then full sets decide whether a passage is a duplicate.
    """

    def __init__(self):
        self.index = defaultdict(list)
        self.seen = []

    def keep(self, words):
        current = shingles(words)
        if not current:
            return False
        n = len(current)
        prefix = sorted(current)[:n // 5 + 1]
        possible = {i for gram in prefix for i in self.index.get(gram, ())}
        for i in possible:
            m, earlier = self.seen[i]
            if 5 * min(m, n) < 4 * max(m, n):
                continue
            common = len(current & shingles(earlier))
            if 5 * common >= 4 * (m + n - common):
                return False
        for gram in prefix:
            self.index[gram].append(len(self.seen))
        self.seen.append((n, words))
        return True


def read_examples(archive, paths, ids, dedup):
    examples = []
    paper_frequency = Counter()
    skipped = Counter()
    used = 0
    for paper in ids:
        doc, = json.loads(archive.read(paths[paper]))["documents"]
        if doc["id"] != paper:
            raise ValueError("Filename and document ID disagree")
        tokens_in_paper = set()
        for passage in doc["passages"]:
            label = SECTION_LABELS.get(passage["infons"].get("iao_name_0"))
            if not label:
                skipped["other_section"] += 1
                continue
            text = (passage.get("text") or "").strip()
            words = tokenize(text)
            if len(text) < MIN_CHARS or len(words) < MIN_TOKENS:
                skipped["too_short"] += 1
                continue
            if not dedup.keep(words):
                skipped["near_duplicate"] += 1
                continue
            examples.append((label, words))
            tokens_in_paper.update(words)
        if tokens_in_paper:
            used += 1
            paper_frequency.update(tokens_in_paper)
    summary = {
        "papers_assigned": len(ids), "papers_with_passages": used,
        "passages": len(examples), "excluded_passages": dict(skipped),
        "labels": dict(Counter(y for y, _ in examples)),
    }
    return examples, paper_frequency, summary


def fit(examples, paper_frequency, min_papers=MIN_PAPERS):
    """Multinomial Naive Bayes with Laplace (+1) smoothing and empirical priors."""
    vocabulary = sorted(w for w, n in paper_frequency.items() if n >= min_papers)
    counts = {y: Counter() for y in LABELS}
    totals = Counter()
    for label, words in examples:
        counts[label].update(words)
        totals[label] += 1
    if not vocabulary or any(totals[y] == 0 for y in LABELS):
        raise ValueError("Need a non-empty vocabulary and examples of every section")
    denominators = {
        y: sum(counts[y][w] for w in vocabulary) + len(vocabulary) for y in LABELS
    }
    return {
        "format_version": 1,
        "source": "CoDiet-Gold-public v1.0, Lain & Posma, doi:10.5281/zenodo.17610205",
        "labels": list(LABELS),
        "log_priors": [round(log(totals[y] / len(examples)), 10) for y in LABELS],
        "weights": {
            w: [round(log((counts[y][w] + 1) / denominators[y]), 10) for y in LABELS]
            for w in vocabulary
        },
    }


def evaluate(rows, choose):
    """Use all examples. An unknown prediction counts as a miss."""
    matrix = [[0] * len(LABELS) for _ in LABELS]
    unknown = Counter()
    for label, words in rows:
        guess = choose(words)
        if guess is None:
            unknown[label] += 1
        else:
            matrix[LABELS.index(label)][LABELS.index(guess)] += 1
    per_class = {}
    correct, sum_f1 = 0, 0.0
    for i, label in enumerate(LABELS):
        tp = matrix[i][i]
        gold = sum(matrix[i]) + unknown[label]
        pred = sum(row[i] for row in matrix)
        f1 = 2 * tp / (gold + pred) if (gold + pred) else 0
        correct += tp
        sum_f1 += f1
        per_class[label] = {
            "support": gold, "predicted": pred,
            "precision": round(tp / pred, 6) if pred else 0,
            "recall": round(tp / gold, 6) if gold else 0,
            "f1": round(f1, 6),
        }
    return {
        "accuracy": round(correct / len(rows), 6),
        "macro_f1": round(sum_f1 / len(LABELS), 6),
        "correct": correct, "abstained": sum(unknown.values()),
        "abstained_by_label": dict(unknown),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def train(data):
    if hashlib.sha256(data.read_bytes()).hexdigest() != ZIP_SHA256:
        raise ValueError("Expected the original CoDiet-Gold-public.zip v1.0, record 17610205")
    with ZipFile(data) as archive:
        paths = {Path(n).stem: n for n in archive.namelist()
                 if re.fullmatch(r"CoDiet-Gold-public/PMC[0-9]+\.json", n)}
        fit_ids, held_out_ids = paper_split(paths)
        dedup = Deduplicator()
        training, freq, train_stats = read_examples(archive, paths, fit_ids, dedup)
        model = fit(training, freq)
        baseline = max(LABELS, key=train_stats["labels"].get)
        validation, _, val_stats = read_examples(archive, paths, held_out_ids, dedup)

    classifier = SectionClassifier(model)

    def classify(words):
        scores = classifier.scores(words)
        if scores is None:
            return None
        return LABELS[max(range(len(scores)), key=scores.__getitem__)]

    report = {
        "source": model["source"], "sha256": ZIP_SHA256,
        "seed": SEED, "split_unit": "paper",
        "min_characters": MIN_CHARS, "min_tokens": MIN_TOKENS,
        "min_training_papers_per_word": MIN_PAPERS,
        "vocabulary_size": len(model["weights"]),
        "deduplication": "5-word shingle Jaccard >= 0.80, training first",
        "labels_from": "BioC iao_name_0 section metadata, not manual passage labels",
        "training": train_stats, "validation": val_stats,
        "matrix_orientation": "Rows are source labels, columns are predictions",
        "matrix_labels": list(LABELS),
        "majority_baseline": {"label": baseline, **evaluate(validation, lambda _: baseline)},
        "multinomial_nb": evaluate(validation, classify),
    }
    return model, report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path, help="Path to CoDiet-Gold-public.zip")
    cli.add_argument("--model", type=Path, default=MODEL_PATH)
    cli.add_argument("--metrics", type=Path, default=METRICS_PATH)
    args = cli.parse_args()
    paths = {p.resolve() for p in (args.data, args.model, args.metrics)}
    if len(paths) != 3:
        cli.error("Data, model and metrics must be distinct paths")
    model, report = train(args.data)
    for path, obj, indent in [(args.model, model, 0), (args.metrics, report, 2)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=indent) + "\n", encoding="utf-8", newline="\n")
    for key in ("training", "validation"):
        print(f"{key}: {report[key]['passages']:,} passages")
    for key in ("majority_baseline", "multinomial_nb"):
        metrics = report[key]
        print(f"{key}: accuracy {metrics['accuracy']:.2%}, macro-F1 {metrics['macro_f1']:.2%}")


if __name__ == "__main__":
    main()
