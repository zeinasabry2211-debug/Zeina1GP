# Module 2 — Semantic Grading Model

Documentation for the **answer grading** (semantic similarity) component of the Zeina AI service.

---

## Part 1 — Implementation, preprocessing, and pipeline

*(No evaluation results in this section.)*

### 1.1 Role in the system

Module 2 scores how closely a **student answer** (from OCR text) matches a **model answer** and optional **exam keywords**. It produces a semantic score (0–100) that feeds the fusion step in `pipeline.py` together with Module 3 personality adjustment.

### 1.2 Models compared (thesis evaluation)

| Model | Type | Weights / artifact |
|--------|------|---------------------|
| **STS-B BERT (Zeina)** | Siamese bi-encoder, fine-tuned on STS-B | `models/zeina/sts_bert/` (`modules.json` + transformer weights) |
| **MiniLM (pretrained)** | Sentence-Transformers baseline | `sentence-transformers/all-MiniLM-L6-v2` (Hugging Face) |
| **TF-IDF cosine** | Lexical baseline | No trainable weights; fitted per batch of sentence pairs in eval |

Production default (`SEMANTIC_MODEL=auto`): use STS-B export if present, else MiniLM.

### 1.3 STS-B BERT architecture

- Base: `bert-base-uncased` (via Sentence-Transformers export).
- Training objective: semantic textual similarity on **STS-Benchmark** (sentence pairs, scores 0–5 rescaled to 0–1).
- Inference: encode student and model sentences → **cosine similarity** in embedding space (clipped to [0, 1]).

Training notebook: `scripts/colab_stsb_bert_finetune.ipynb`.

### 1.4 Preprocessing

#### Text (both sentences)

- No heavy normalization in production grading; HTML stripped in `pipeline.py` via `strip_html()` and whitespace collapse.
- Evaluation uses raw STS-B validation sentences from GLUE.

#### TF-IDF keyword path (production + eval baseline)

- `TfidfVectorizer`: lowercase, `ngram_range=(1, 2)`, `max_features=8000` (eval) or dynamic top terms (production `extract_key_terms`).
- Cosine similarity between sparse TF-IDF vectors of the two sentences.

#### Embeddings (BERT / MiniLM)

- `SentenceTransformer.encode()` with batch size 64 in evaluation.
- L2-normalized dot product → cosine similarity, clipped to [0, 1].

**No feature scaling** is applied to embeddings; models are used as exported.

### 1.5 Scoring formula (production)

Implemented in `grade_semantic.py` → `grade_answer()`:

1. **Cosine similarity** `cos ∈ [0, 1]` between student and model answer embeddings.
2. **Keyword coverage** `kw ∈ [0, 1]`: weighted fraction of key terms (TF-IDF from model answer + optional teacher keywords) found in the student text.
3. **Weighted blend** (configurable via env):

   `base_score = (w_cos × cos + w_kw × kw) × max_marks`

   Defaults: `SEMANTIC_COSINE_WEIGHT=0.7`, `SEMANTIC_KEYWORD_WEIGHT=0.3`.

### 1.6 End-to-end pipeline integration

```
Exam image
    → Module 1 OCR → student text
    → Module 3 personality → trait scores (optional adjustment)
    → Module 2 grade_answer(student, model, keywords) → semantic_score
    → Fusion: final_score = semantic_score + personality_adjustment
```

Relevant files:

| File | Responsibility |
|------|----------------|
| `grade_semantic.py` | Model load, embedding similarity, keyword coverage, `grade_answer()` |
| `pipeline.py` | OCR → traits → semantic grade → feedback |
| `config.py` | `SEMANTIC_MODEL`, weights, `ZEINA_STS_BERT_DIR` |
| `evaluation/eval_module2_semantic.py` | STS-B validation benchmark (3 models) |

### 1.7 Dataset (evaluation only)

- **STS-Benchmark** via `datasets.load_dataset("glue", "stsb")`.
- **Split used:** `validation` (1,500 scored pairs; GLUE test labels are hidden).
- Labels: human similarity 0–5 → divided by 5 → **[0, 1]**.

### 1.8 How to run evaluation (implementation test)

```bash
cd ai-service
python evaluation/eval_module2_semantic.py
```

Requires `models/zeina/sts_bert/` for the primary model.

---

## Part 2 — Results, comparisons, and figures

### 2.1 Summary table (STS-B validation, n = 1,500)

| Model | Pearson | Spearman | MAE | RMSE | R² |
|--------|---------|----------|-----|------|-----|
| STS-B BERT (Zeina) | 0.877 | 0.875 | 0.122 | 0.157 | 0.727 |
| MiniLM (pretrained) | 0.871 | 0.867 | 0.137 | 0.177 | 0.650 |
| TF-IDF cosine | 0.708 | 0.716 | 0.182 | 0.241 | 0.357 |

**Best overall:** STS-B BERT (Zeina) on Pearson, Spearman, MAE, RMSE, and R².

Saved metrics: `evaluation/results/module2_semantic/semantic_comparison.csv` (and `.json`).

### 2.2 Comparison bar charts

| Figure | Path |
|--------|------|
| **Multi-metric model comparison (main)** | `evaluation/results/module2_semantic/models_comparison_grouped.png` |
| Pearson bar | `evaluation/results/module2_semantic/pearson_bar.png` |
| Spearman bar | `evaluation/results/module2_semantic/spearman_bar.png` |
| MAE bar | `evaluation/results/module2_semantic/mae_bar.png` |
| All metrics grouped | `evaluation/results/module2_semantic/metrics_grouped_bar.png` |

![Module 2 model comparison](../evaluation/results/module2_semantic/models_comparison_grouped.png)

### 2.3 Scatter curves (predicted vs human similarity)

| Model | Figure |
|--------|--------|
| STS-B BERT | `evaluation/results/module2_semantic/scatter_sts-b.png` |
| MiniLM | `evaluation/results/module2_semantic/scatter_minilm.png` |
| TF-IDF | `evaluation/results/module2_semantic/scatter_tfidf.png` |

Each plot: x = reference similarity, y = predicted; dashed diagonal = perfect agreement.

### 2.4 Regenerating figures from CSV

```bash
python evaluation/plot_results.py --module 2
```

---

## References

- STS-Benchmark: [GLUE STS-B](https://huggingface.co/datasets/glue/viewer/stsb)
- Sentence-Transformers: [sbert.net](https://www.sbert.net/)
