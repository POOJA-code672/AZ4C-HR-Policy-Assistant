# Research Note: HR Policy Assistant

## 1. Chunking: How I Split the Handbook

| Option | How it works | Good for | Problem |
|---|---|---|---|
| By section heading | Splits the handbook using numbered section headings and preserves section titles and numbers. | Structured employee handbooks; keeps related policy information together. | Very long sections may contain multiple topics. |
| Fixed size with overlap | Splits text into chunks of a fixed word/token count with overlapping content. | Large unstructured documents. | May separate tables, rules, or related sentences. |
| Paragraph-based | Splits content using paragraph boundaries. | Documents with clear paragraph structure. | Can lose section-level context. |

**I chose:** Section-heading-based chunking.

**Because:** The handbook is organized into numbered sections. Keeping each section together preserves its context, heading, and section number, making answers easier to trace to the original policy.

## 2. Retrieval: How I Find the Right Section

| Option | How it works | Good for | Problem |
|---|---|---|---|
| Keyword (BM25) | Ranks sections using query-term relevance and term frequency. | Exact policy terms, numbers, and structured documents. | Can miss relevant content when different words express the same meaning. |
| Vector search | Converts text and questions into embeddings and retrieves semantically similar content. | Paraphrased questions and meaning-based search. | Requires an embedding model and additional computation. |
| Hybrid | Combines keyword and vector retrieval into a single ranking. | Queries requiring both exact matching and semantic understanding. | More complex to implement and tune. |

**I chose:** BM25-based keyword retrieval with additional matching improvements.

**Because:** The handbook is relatively small and contains precise policy terms, section numbers, and numerical limits. Keyword retrieval is lightweight, explainable, and does not require an external embedding API. I also added synonym handling, title matching, and section-specific ranking boosts to improve retrieval.

Vector and hybrid retrieval were researched as alternatives but were not implemented or benchmarked in this version.

## 3. Stopping Made-up Answers

The assistant uses a refusal-first approach:

- Returns "Please ask HR." for empty or invalid questions.
- Rejects questions when the retrieval score is below a threshold or there are insufficient matching terms.
- Returns an answer only when relevant evidence is found in the selected handbook section.
- Rejects questions about obsolete or superseded policies.
- Detects common prompt-injection attempts and requests for confidential information, such as private passwords.
- Returns the relevant section number and title with supported answers.

This reduces unsupported answers and makes responses traceable to the handbook. Pattern-based safety checks are not a complete security guarantee; broader adversarial testing would be needed.

## 4. My Test Set and Accuracy

My evaluation test set is stored in `tests/evaluation_qa.json`. It contains 20 questions, including direct questions, paraphrased questions, numerical policy questions, unsupported questions, obsolete-policy questions, and a prompt-injection attempt.

Evaluation command:

`python tests/evaluate.py`

| Measure | Result |
|---|---:|
| Questions in test set | 20 |
| Correct answer or expected refusal | 20/20 |
| Correct section or expected None | 20/20 |
| Unsupported/unsafe questions correctly refused | 3/3 |
| Covered questions incorrectly refused | 0/17 |
| Overall evaluation accuracy | 100% |

**The questions it gets wrong, and why:** No failures were observed in the current 20-question evaluation set.

**What I would try next:**
- Expand the test set with more paraphrases and multi-part questions.
- Test longer and more complex handbook sections.
- Evaluate retrieval on unseen questions.
- Experiment with vector and hybrid retrieval and compare their measured results.
- Strengthen prompt-injection and refusal testing.

## References

1. Robertson, S. and Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* https://doi.org/10.1561/1500000019
2. Sentence Transformers documentation: Semantic Search. https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html
3. Elastic documentation: Hybrid Search. https://www.elastic.co/docs/solutions/search/hybrid-search

## Evaluation Note

The reported 100% accuracy is measured only on the 20 questions in this project's evaluation dataset. It should not be interpreted as guaranteed accuracy on unseen questions or real-world employee queries.