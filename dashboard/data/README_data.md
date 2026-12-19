# Dashboard data (final BERTopic model, 26 themes)

Built from Syaf's final files: bertopic_topics_labeled (1).csv and bertopic_doc_topics (1).csv.
36,782 posts, 26 themes, 0 outliers (outliers were reassigned with reduce_outliers).

| File | Contents |
|---|---|
| topic_info.csv | Theme ID, number of posts, share, BERTopic name, top 10 keywords |
| topic_labels.csv | Syaf's theme label, a short label for charts, burden type |
| topic_words.csv | Top 10 keywords per theme with c-TF-IDF weights |
| topic_map.csv | 2D position of each theme for the theme map |
| doc_topics.csv | Anonymised post number (p00001 ...), date, month and theme of every post (no text, no usernames, no Reddit IDs) |
| lda_doc_topics_tuned.csv | Tuned LDA topic of every post, with the same anonymised post numbers |
| lda_*_tuned.csv, lda_sklearn_tuning_grid.csv | Tuned LDA topics, tuning grid and comparison with BERTopic (Nurin) |
| post_summaries.csv | Three reviewed, paraphrased summaries per theme (no original post text) |
| topic_coverage_scores.csv | Guidance coverage per theme from the validation agent (Syaf) |
| journey_stages.csv | Caregiving journey stage of each theme |

Notes:
- Keywords were recalculated with BERTopic's c-TF-IDF formula after removing filler words
  (hes, shes, doesnt, ive, ago, dont ...). Theme assignments are unchanged.
- Theme map (our own, not BERTopic's built-in intertopic distance map): centroid of MiniLM embeddings of up to 300 posts per theme, cosine distance, MDS (random_state=42).
- Burden types and journey stages are a DRAFT by Puteri for group review.

- post_validations.csv: 5 sample results per theme for the Post Fact-Check tab. Each caregiver issue is
  paraphrased, so no sentence from a Reddit post is shown.
- evaluation_metrics.csv: C_v, NPMI and topic diversity of baseline LDA, tuned LDA and BERTopic (notebook 05).
- Keywords shown in the dashboard have filler words removed; the metrics in 05 use BERTopic's original keywords.
