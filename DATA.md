# Data and attribution

This project uses **CoDiet-Gold-public v1.0**, a collection of 450 biomedical papers in BioC JSON. The original annotations and documents belong to their respective authors. This portfolio project is independent of the CoDiet research team.

- **Dataset** — Antoine Lain and Joram Posma (2025), [CoDiet corpus, v1.0](https://doi.org/10.5281/zenodo.17610205). The release lists [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The underlying articles have individual reuse conditions.
- **Paper** — A. D. Lain, S. Go, A. Mahmud et al. (2026), [Biomedical text corpora for multi-entity recognition in diet-related metabolic syndrome research](https://doi.org/10.1038/s41597-026-08594-1), *Scientific Data*.
- **Public file** — [CoDiet-Gold-public.zip](https://zenodo.org/records/17610205/files/CoDiet-Gold-public.zip?download=1) from Zenodo record 17610205. The [later combined release](https://zenodo.org/records/22097882) has a different document set. Using it changes the experiment.

## Reproducing the data selection

Run `python fetch_data.py` from the repository root. It downloads only the public ZIP and checks its SHA-256 before saving it in the ignored `data/` folder. If you already have this exact file, put it in that folder and run the same command to verify it. The script leaves any existing file in place.

| Item | Value |
| --- | --- |
| Archive size | 12,518,884 bytes |
| SHA-256 | `7f78355c42c6ce45f6ef575921477dda092052520a0495e55452c01bdfdbfa58` |
| Split | Sort paper IDs, shuffle with Python's `random.Random(20261214)`, hold out the first 45, train on the remaining 405 |
| Purpose | Internal validation on new papers from the same corpus |

The repository includes a fitted model and aggregate results. It excludes the article files, annotation files and the private split. All interactive examples are fictional. The derived model contains vocabulary words, class priors and estimated word likelihoods. The training procedure is described in the [README](README.md). Check the source terms before reusing the data or model, especially for commercial work.
