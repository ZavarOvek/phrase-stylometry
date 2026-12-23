**English** | [Українська](README.uk.md)

[![CI](https://github.com/ZavarOvek/phrase-stylometry/actions/workflows/ci.yml/badge.svg)](https://github.com/ZavarOvek/phrase-stylometry/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

# Phrase Stylometry — Syntactic Phrase Analysis of Authorial Style

Compares authors' styles by the phrases they use. It takes one text per author
and produces tables and plots: phrase frequencies, unique phrases, similarity
between authors. Phrases are extracted with `spaCy` dependency parsing,
similarity is computed from `Word2Vec` vectors and the Jaccard index.

## Phrase types

| Type | Dependency pattern | Example |
|---|---|---|
| verbal | verb + object/oblique noun (`obj`, `iobj`, `obl`, `nmod`), verb + adverb (`advmod`) | `читати книга`, `читати швидко` |
| nominal | adjective + noun, noun + noun | `давній книга`, `голос серце` |
| adverbial | adverb + the verb/adjective/adverb it modifies | `швидко читати` |
| predicative | subject noun + verb predicate (`nsubj`) | `воїн читати` |

Words are stored as lemmas, so «давня книга» ("ancient book") appears as
`давній книга`.

Subject + predicate has its own type because in Ukrainian grammar it is the
grammatical basis of a clause, not a word combination; English-oriented phrase
statistics usually count it with verb + object pairs. A verb–adverb link is
counted under both types, verbal and adverbial.

## Installation

```bash
pip install -r requirements.txt
python -m spacy download uk_core_news_lg
```

`uk_core_news_lg` is a large model (~230 MB). For faster runs you can point
to a smaller one with `--spacy-model uk_core_news_sm` (lower POS/dependency
accuracy, but enough to verify the pipeline).

## Data layout

Put one `.txt` file per author into a directory (default: `Samples/`):

```
Samples/
├── Author1_Title.txt
└── Author2_Title.txt
```

The file name (without the extension) is used as the author identifier.

Apostrophes inside words (`’`, `ʼ`, `‘`, `` ` ``, `´`, …) are normalized to the
ASCII `'` before parsing, because that is the only form the Ukrainian
lemmatizer's dictionary recognizes. Quotation marks around words are not touched.

If no author yields a single phrase (empty files, or nothing survives
extraction and filtering because of a wrong language, a wrong spaCy model or a
too strict `--min-word-length`), the run stops with an error that lists every author and
the likely cause, and exits with code 1. If only some authors are empty, the
run continues and prints a warning for each of them.

## Running

```bash
python main.py
```

With options:

```bash
python main.py --text-dir Samples --output-dir results --top-n 15
```

| Flag | Default | Description |
| --- | --- | --- |
| `--text-dir` | `Samples` | directory with the authors' `.txt` files |
| `--output-dir` | `results` | where to write tables and plots |
| `--spacy-model` | `uk_core_news_lg` | spaCy pipeline (POS + dependency parsing required) |
| `--max-words` | `10000` | truncate each author's text to N words |
| `--min-word-length` | `3` | min. word length within a phrase |
| `--top-n` | `10` | how many top phrases per author/type to plot |
| `--w2v-vector-size` / `--w2v-window` / `--w2v-epochs` | `100` / `3` / `20` | Word2Vec hyperparameters |
| `--vibe` | `clean` | console output style — `clean` or `gothic` (see below) |

## Output

The `results/` directory will contain:

- `statistics.xlsx` — overall statistics per author
- `phrases_by_type.xlsx` — phrase vocabularies by type (verbal/nominal/adverbial/predicative)
- `uniqueness_analysis.png` — unique vs. shared phrases
- `top{N}_*.png` — top-N phrases per author for each type
- `pca_analysis.png` — 2D projection of Word2Vec phrase vectors (skipped when
  the corpus has a single author/type group)
- `similarity_heatmap.png` — cosine similarity between authors/types
- `frequency_distribution.png` — phrase frequency distribution
- `average_frequencies.png` — mean/median/max frequency
- `frequency_statistics.xlsx` — the same mean, median and max as a table
- `jaccard_statistics.xlsx` — Jaccard index for every author pair,
  `jaccard_analysis.png` — a plot of one pair (both need at least two authors)

## Code structure

```
phrase_analysis/
├── config.py          # AnalysisConfig — every run parameter in one place
├── extraction.py      # phrase extraction from a spaCy Doc (syntactic dependencies)
├── corpus.py          # reading .txt files → phrase dataframe
├── stats.py           # frequencies, uniqueness, Jaccard index
├── vectorization.py   # Word2Vec, vector aggregation, PCA
├── visualization.py   # all plots (matplotlib/seaborn)
├── messages.py        # console messages in two styles (clean / gothic)
└── pipeline.py        # runs all the stages
main.py                # CLI (argparse)
```

## About `--vibe gothic`

The original version of the script narrated its progress with comments like
*"СЛОВА-ПРИМАРИ ЯКІ ТРЕБА ВИГНАТИ"* ("GHOST-WORDS THAT MUST BE BANISHED") and
*"ЗВІР ПРОКИНУВСЯ"* ("THE BEAST HAS AWAKENED"). It is part of the project's
character, so it stays as a separate message set in `messages.py`:

```bash
python main.py --vibe gothic
```

The flag changes only the console output and the plot titles.

## Known limitations

- `jaccard_analysis.png` shows only the first author pair.
- `Word2Vec` is trained on the phrases extracted in the current run. That is
  little data, so cosine similarity is approximate, and vectors from different
  runs cannot be compared.
- Verbal phrases also include the verb of a relative clause with the noun it
  describes: «людина, яка читає» ("a person who reads") gives `читати людина`.
  Nominal phrases include coordinated nouns, as in «мати і син» ("mother and
  son").
- Phrases with ten frequent words are dropped, among them «бути» (be), «мати»
  (have), «робити» (do) and «говорити» (say). The full list is in `config.py`,
  there is no flag for it.

## Testing

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

The suite runs offline and does **not** need `uk_core_news_lg`: it builds
spaCy `Doc` objects directly from word/lemma/POS/head/dep lists. For plots, the
tests only check that a non-empty PNG is written.
