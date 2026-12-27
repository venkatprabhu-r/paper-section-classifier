"""Predict the likely research section for a paragraph from a paper."""

import argparse
import json
from pathlib import Path
import sys

from section_model import MODEL_PATH, SectionClassifier


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, default=MODEL_PATH)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="A paragraph in English")
    source.add_argument("--stdin", action="store_true", help="Read a paragraph from stdin")
    args = cli.parse_args()
    text = sys.stdin.read() if args.stdin else args.text
    result = SectionClassifier.load(args.model).predict(text)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
