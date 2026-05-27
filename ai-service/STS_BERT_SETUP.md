# Module 2 — Fine-tuned BERT on STS-B (Colab → Zeina1GP)

Replace the default **MiniLM** encoder with a **Siamese BERT-base** model fine-tuned on the **STS-Benchmark** using **cosine similarity loss**. At runtime Zeina1GP still computes:

```
base_score = (0.7 × cosine_similarity + 0.3 × keyword_coverage) × max_marks
```

Keyword coverage is unchanged (TF-IDF + teacher exam keywords).

---

## What you do in Google Colab

1. Open **`scripts/colab_stsb_bert_finetune.ipynb`** in Colab  
   - Upload the notebook from `ai-service/scripts/`, or copy its cells into a new Colab notebook.

2. **Runtime → Change runtime type → GPU** (T4 is enough).

3. Run all cells top to bottom (~15–30 min on GPU).

4. At the end, the notebook:
   - Saves the model to Google Drive (`zeina_sts_bert_export/`), and/or
   - Builds **`zeina_sts_bert.zip`** for download.

5. On your PC, unzip into:

   ```
   C:\Users\DELL\Desktop\Zeina1GP\ai-service\models\zeina\sts_bert\
   ```

   The folder must contain `modules.json` (Sentence Transformers export).

   Either put files **directly** in `sts_bert/`, or unzip so you have
   `sts_bert/zeina_sts_bert/modules.json` — the app detects both layouts.

   Typical files: `config.json`, `modules.json`, `model.safetensors`, `1_Pooling/`

6. In **`ai-service/.env`** set:

   ```env
   SEMANTIC_MODEL=finetuned
   ```

   Or leave `SEMANTIC_MODEL=auto` (default): uses `sts_bert` if the folder exists, else MiniLM.

7. Restart AI service:

   ```powershell
   cd C:\Users\DELL\Desktop\Zeina1GP\ai-service
   .\restart-ai.bat
   ```

8. Check health: `http://localhost:8000/health` → `grading.active` should be **`stsb_bert`** (not `minilm`).

9. **Regrade** submissions on the teacher Review tab so scores use the new encoder.

---

## Training summary (for your thesis write-up)

| Item | Choice |
|------|--------|
| Base encoder | `bert-base-uncased` |
| Architecture | Siamese bi-encoder (shared BERT + mean pooling) |
| Dataset | STS-Benchmark (Semantic Textual Similarity) |
| Loss | `CosineSimilarityLoss` (maps similar pairs close in embedding space) |
| Inference | Cosine similarity between student OCR text and model answer embeddings |
| Fusion | 70% cosine + 30% TF-IDF keyword coverage (same as before) |

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `/health` still shows `minilm` | Folder missing or wrong path; check `models/zeina/sts_bert/modules.json` exists |
| `grading.status: error: ...` | Run `.\.venv\Scripts\pip install sentence-transformers datasets` |
| Colab OOM | Lower `TRAIN_BATCH_SIZE` to 8 in the notebook |
| Scores all very high/low | STS-B is general English; exam domain may need extra fine-tune later on your own (question, model answer) pairs |

---

## Optional: copy from Drive without zip

If you mounted Drive in Colab, copy the export folder:

```
/content/drive/MyDrive/zeina_sts_bert_export/
```

into `ai-service/models/zeina/sts_bert/` on your machine.
