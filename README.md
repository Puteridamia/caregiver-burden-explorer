# Caregiver Burden Explorer

CSC649 group project, Universiti Teknologi MARA (UiTM).
Team: Puteri, Syaf, Nurin, Najmi.

Family caregivers of people with dementia often ask for help on online forums, but nobody can read thousands
of posts, and the advice they find there is not checked against trusted sources. This project:

1. finds the main caregiver burdens in 36,782 r/dementia posts with **BERTopic** (compared against an **LDA** baseline),
2. checks each theme against a **verified knowledge base** of 54 health documents, and
3. answers caregiver questions only from those documents with a **RAG chatbot** that cites its sources,

all inside one **Streamlit dashboard**.

## Pipeline

```
Reddit posts (Arctic Shift)
  -> cleaning and de-identification
  -> sentence embeddings (all-MiniLM-L6-v2)
  -> UMAP + HDBSCAN -> BERTopic, 26 themes      (LDA baseline and tuned LDA for comparison)
  -> verified knowledge base: 54 documents -> 1,643 chunks -> FAISS index
  -> validation agent: topic coverage per theme
  -> Streamlit dashboard with a RAG chatbot (Gemini 3.5 Flash-Lite)
```

## Repository structure

| Folder | Contents |
|---|---|
| `notebooks/` | Every step of the pipeline, in order (outputs cleared for privacy) |
| `dashboard/` | Streamlit app (`app.py`), RAG code (`rag.py`) and the data the app reads |
| `knowledge_base/` | `kb_sources.csv`: title, organisation, year and URL of the 54 verified documents |
| `results/` | Evaluation tables and figures used in the report and slides |

| Notebook | Step |
|---|---|
| `01_data_cleaning.ipynb` | Remove deleted and moderator posts, duplicates, links and posts under 20 words |
| `02_data_deid.ipynb` | Replace names (spaCy) and usernames, emails, phone numbers and links (regex rules) with tags |
| `02b_eda_summary.ipynb` | Data checks and summary statistics |
| `03a_lda_tuning.ipynb` | LDA tuning (18 models) and comparison with BERTopic |
| `03b_bertopic_tuning_labeling.ipynb` | BERTopic tuning, outlier reduction, labels, silhouette and outlier ratio |
| `03c_bertopic_baseline_tuning.ipynb` | Default BERTopic baseline and the tuning grid behind the final settings |
| `04_lda_baseline.ipynb` | LDA baseline (K=25, Bag-of-Words) and topic overlap with BERTopic |
| `05_model_evaluation.ipynb` | C_v, NPMI and topic diversity for baseline LDA, tuned LDA and BERTopic |
| `06_verified_kb_faiss.ipynb` | Knowledge base: text extraction, OCR, cleaning, chunking, FAISS index |
| `07_topic_validation_agent.ipynb` | Validation agent: checks 100 posts per theme against the knowledge base (posts with no caregiving issue marked Not applicable) |
| `08_validation_benchmark.ipynb` | Checks the agent against a manual label for 20 posts |

## Key results

| Model | Topics | C_v | NPMI | Topic diversity |
|---|---|---|---|---|
| LDA baseline | 25 | 0.497 | 0.118 | 0.804 |
| Tuned LDA | 25 | 0.491 | 0.139 | 0.872 |
| BERTopic (final) | 26 | 0.523 | 0.149 | 0.577 |

- HDBSCAN first left 50.5% of posts as outliers (silhouette 0.464). After reassigning them to the nearest theme,
  every post has a theme, but the silhouette fell to 0.144.
- The largest theme is caring for a father (7,633 posts).
- LDA and BERTopic group posts differently (NMI 0.201).
- Coverage of each theme by the knowledge base: `results/topic_coverage_scores.csv`.
- The validation agent agreed with a manual check on 50% of 20 posts (Cohen's kappa 0.32), so its coverage figures are rough estimates (`results/validation_benchmark_metrics.csv`).

Source files: `results/evaluation_metrics.csv` (notebook 05) and `results/bertopic_silhouette_eval.csv` (notebook 03b).

## Run the dashboard

```
cd dashboard
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The Ask tab needs two things that are not in this repository:

1. **A Gemini API key.** Create `dashboard/.streamlit/secrets.toml` containing
   `GEMINI_API_KEY = "your-key"`. Never commit this file.
2. **The knowledge base index** (`dashboard/verified_kb_index/`). It holds the full text of the source documents,
   so it is not published. Rebuild it with `notebooks/06_verified_kb_faiss.ipynb` from the documents listed in
   `knowledge_base/kb_sources.csv`.

All other tabs work without them.

## Data and privacy

- **Dataset:** public posts from r/dementia, January 2022 to November 2026 (43,593 raw posts, 36,782 after cleaning),
  downloaded with the Arctic Shift download tool: https://arctic-shift.photon-reddit.com/download-tool
  (project: https://github.com/ArthurHeitmann/arctic_shift).
- Raw and cleaned post text, usernames and Reddit post IDs are **not** included in this repository.
  Dashboard files use anonymised post numbers (p00001, p00002, ...).
- Notebook outputs were cleared because some of them displayed post text.
- The chatbot is for information only and is not medical advice.

## Team

| Member | Main contributions |
|---|---|
| Puteri | Dataset collection, data cleaning, verified knowledge base and FAISS index, RAG chatbot, core Streamlit dashboard |
| Syaf | BERTopic baseline, tuning and labelling, silhouette and outlier evaluation, validation agent |
| Nurin | De-identification, LDA tuning, BERTopic vs LDA tab, post summaries, Post Fact-Check tab |
| Najmi | EDA check, LDA baseline, C_v and diversity evaluation (05), validation agent benchmark, demo video |
