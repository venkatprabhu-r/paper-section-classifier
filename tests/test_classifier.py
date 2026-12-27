"""Fast offline checks. The original data archive is not required."""

import io
import json
import math
from pathlib import Path
import random
import unittest
from zipfile import ZipFile

from section_model import HEADING_WORDS, LABELS, SectionClassifier, tokenize
from train import (
    Deduplicator, METRICS_PATH, evaluate, fit, paper_split, read_examples, shingles,
)


class PreparationTests(unittest.TestCase):
    def test_skip_headings_numbers_and_punctuation(self):
        self.assertEqual(
            tokenize("2. MATERIALS & METHODS: 18 adults, 3 days; Results: age."),
            ["adults", "days", "age"],
        )

    def test_split_is_reproducible_and_disjoint(self):
        ids = [str(i) for i in range(450)]
        train, valid = paper_split(ids)
        self.assertEqual((train, valid), paper_split(reversed(ids)))
        self.assertFalse(set(train).intersection(valid))
        self.assertEqual((len(train), len(valid)), (405, 45))
        with self.assertRaises(ValueError):
            paper_split(ids[:-1] + [ids[0]])

    def test_section_metadata_only_supplies_labels(self):
        words = "Researchers measured fasting glucose using a standard questionnaire. " * 5
        passages = [
            {"infons": {"iao_name_0": section, "section_title_1": "leakword"}, "text": t}
            for section, t in [
                ("materials section", words), ("methods section", words),
                ("textual abstract section", words), ("discussion section", "Very short."),
            ]
        ]
        data = {"documents": [{"id": "fake", "passages": passages}]}
        with ZipFile(io.BytesIO(), "w") as archive:
            archive.writestr("file.json", json.dumps(data))
            rows, freq, stats = read_examples(
                archive, {"fake": "file.json"}, ["fake"], Deduplicator()
            )
        self.assertEqual(rows, [("Methods", tokenize(words))])
        self.assertNotIn("leakword", freq)
        self.assertEqual(freq["researchers"], 1)  # document frequency, not word count
        self.assertEqual(
            stats["excluded_passages"],
            {"too_short": 1, "near_duplicate": 1, "other_section": 1},
        )

    def test_near_duplicate_across_splits(self):
        index = Deduplicator()
        sample = [f"word{i}" for i in range(50)]
        self.assertTrue(index.keep(sample))
        self.assertFalse(index.keep(sample + ["supplement"]))
        self.assertFalse(index.keep(sample))
        self.assertTrue(index.keep(list(reversed(sample))))

    def test_duplicate_index_matches_brute_force(self):
        rng = random.Random(123)
        index = Deduplicator()
        kept = []
        for _ in range(100):
            words = [str(i) for i in range(rng.randint(30, 60))]
            for _ in range(rng.randint(0, 4)):
                words[rng.randrange(len(words))] = "changed"
            candidate = shingles(words)
            expected = all(len(s & candidate) / len(s | candidate) < 0.8 for s in kept)
            self.assertEqual(index.keep(words), expected)
            if expected:
                kept.append(candidate)


class ClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifier = SectionClassifier.load()

    def test_laplace_smoothing_and_repeated_tokens(self):
        rows = [
            (y, ["common", "aim" if y == "Introduction" else "estimate"])
            for y in LABELS
        ]
        model = fit(rows, {"aim": 1, "estimate": 3, "common": 4}, min_papers=1)
        clf = SectionClassifier(model)
        scores = clf.scores(["aim", "aim"])
        self.assertAlmostEqual(scores[0], math.log(1 / 4) + 2 * math.log(2 / 5))
        self.assertAlmostEqual(scores[1], math.log(1 / 4) + 2 * math.log(1 / 5))
        self.assertEqual(clf.predict("aim aim")["label"], "Introduction")
        self.assertEqual(clf.predict("common")["label"], "Introduction")  # stable tie

    def test_vocabulary_is_word_only(self):
        self.assertTrue(HEADING_WORDS.isdisjoint(self.classifier.weights))
        for word in self.classifier.weights:
            self.assertEqual(tokenize(word), [word])

    def test_unknown_text_abstains(self):
        for sample in ["", "Methods, Discussion, RESULTS", "xqfzy123456"]:
            self.assertIsNone(self.classifier.predict(sample)["label"])

    def test_example_is_classified_with_an_explanation(self):
        sample = "Participants provided written informed consent and completed a questionnaire."
        prediction = self.classifier.predict(sample)
        self.assertEqual(prediction["label"], "Methods")
        self.assertTrue(prediction["words_favouring_prediction"])
        self.assertGreater(prediction["log_score_margin"], 0)

    def test_evaluation_penalises_unknowns(self):
        rows = [("Results", ["a"]), ("Discussion", [])]
        result = evaluate(rows, lambda x: "Results" if x else None)
        self.assertEqual(result["abstained"], 1)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["macro_f1"], 0.25)

    def test_summary_matches_confusion_matrix(self):
        report = json.loads(Path(METRICS_PATH).read_bytes())
        self.assertEqual(len(self.classifier.weights), report["vocabulary_size"])
        for name in ["majority_baseline", "multinomial_nb"]:
            result = report[name]
            m = result["confusion_matrix"]
            correct = sum(row[i] for i, row in enumerate(m))
            total = sum(map(sum, m)) + result["abstained"]
            self.assertEqual(total, report["validation"]["passages"])
            self.assertEqual(correct, result["correct"])
            self.assertAlmostEqual(correct / total, result["accuracy"], places=6)


if __name__ == "__main__":
    unittest.main()
