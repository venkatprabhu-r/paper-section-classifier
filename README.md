# Identifying the section of a biomedical paper

Paste an English research paragraph to estimate whether it came from the **Introduction**, **Methods**, **Results** or **Discussion**. The tool shows the next most likely section and the words that helped it decide. It can help sort excerpts when section headings are missing.

**Try it offline.** Choose **Code → Download ZIP**, extract it and open [demo.html](demo.html) in your browser. Switch from **Study design** to **Interpretation** to see how the evidence changes. The model runs locally without an account, API key or Python installation.

![Offline classifier predicting Methods from a fictional paragraph, with the runner-up and five supporting words](docs/preview.png)

## Try one example

```sh
python predict.py --text "Participants provided written informed consent and completed a questionnaire."
```

The prediction is **Methods**. In the longer *Study design* example, words like *questionnaire* and *consent* favour Methods over Results. The numbers beside each word show its contribution to the difference between those two log scores. They are not confidence percentages.

```python
from section_model import SectionClassifier

model = SectionClassifier.load()
print(model.predict("Participants provided written informed consent and completed a questionnaire."))
```

## Validation on unseen papers

The model agreed with the source section label for **1,027 of 1,245 passages** across 45 held-out papers. The baseline always predicts Methods, the most frequent training label.

| Method | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Always Methods | 33.65% | 12.59% |
| Multinomial Naive Bayes | **82.49%** | **80.72%** |

Macro-F1 gives each section equal weight. The [full report](reports/metrics.json) includes per-class precision and recall. Each row below shows where the model assigned paragraphs from one source section.

| Source ↓ / prediction → | Introduction | Methods | Results | Discussion |
| --- | ---: | ---: | ---: | ---: |
| Introduction | **134** | 16 | 0 | 28 |
| Methods | 7 | **384** | 21 | 7 |
| Results | 4 | 14 | **243** | 46 |
| Discussion | 51 | 1 | 23 | **266** |

The largest error was **51 Discussion passages predicted as Introduction**. Both sections often refer to earlier studies. Testing whether neighbouring paragraphs reduce that confusion would be a useful next experiment.

## Training decisions

- Assign complete papers to the training and validation sets before learning the vocabulary. Of 405 training papers, 401 supplied **11,561 eligible passages**.
- Derive labels from the BioC `iao_name_0` field, grouping Materials with Methods. Use only the passage text for prediction. Exclude common heading words, paper IDs, offsets and annotations from the features.
- Keep passages with at least 220 characters and 25 eligible tokens. Drop near duplicates with a Jaccard similarity of at least 0.80 over sets of five-word sequences, processing training first. One training passage was removed.
- Lowercase ASCII words of 2–32 letters and keep terms seen in at least ten training papers. Fit multinomial Naive Bayes with a **5,753-word vocabulary**, observed class frequencies and add-one smoothing.
- Add each recognised word's log likelihood to each class's log prior. Rank the totals. The [saved model](models/section.json) stores the log priors and weights. With no known words, it returns no label.

## Scope and limitations

The labels come from article structure. A Discussion paragraph can contain background information, so these scores measure agreement with the paper's section metadata. There was no independent human labelling of individual passages. Short snippets, other domains and mixed-purpose passages may be less reliable. Use the result as a suggestion when organising excerpts.

## Reproduce the experiment

Use Python 3.10 or newer from the repository root. The Python scripts use the standard library. The first command needs an internet connection unless the verified ZIP is already in `data/`. Retraining replaces the local model and report. See [Data and attribution](DATA.md) for the exact release and checksum.

```sh
python fetch_data.py
python train.py --data data/CoDiet-Gold-public.zip
python build_demo.py
python build_demo.py --check
python -m unittest discover -s tests -v
```

With Node.js 18+ on your path, compare the JavaScript and Python predictions. Run the first command for seven small examples or the second to include all 1,245 validation passages.

```sh
python tests/js_parity.py
python tests/js_parity.py --data data/CoDiet-Gold-public.zip
```

## Credits

A biomedical NLP portfolio project by **Venkatprabhu R**. Codex assisted with implementation, experiments, testing and documentation. The data come from [Lain and Posma's CoDiet corpus](https://doi.org/10.5281/zenodo.17610205). See [DATA.md](DATA.md) for attribution and reuse conditions.
