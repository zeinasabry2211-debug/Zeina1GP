# Local OCR: Ollama vs finetuned TrOCR

## Which option is “finetuned”?

| Setup | Finetuned on IAM handwriting? | Runs locally? |
|--------|------------------------------|---------------|
| **`OCR_PROVIDER=trocr`** + `OCR_MODE=finetuned` | **Yes** — your Zeina TrOCR checkpoint | Yes |
| **`OCR_PROVIDER=local`** | **Yes** if `models/zeina/trocr/model.safetensors` exists | Yes |
| **`OCR_PROVIDER=ollama`** + `llama3.2-vision` | No (general vision model) | Yes |
| Custom Ollama model (`ollama create`) | Only if you converted **your** fine-tune to GGUF | Yes |

**Thesis Module 1 (IAM finetuned OCR)** is implemented as **TrOCR**, not as a stock Ollama pull. Ollama is still useful for fully local, no-API OCR when you accept a general vision model, or after you build a custom Ollama model from your own weights.

---

## A. Finetuned local OCR (recommended)

### 1. Copy checkpoints from research repo

```powershell
cd C:\Users\DELL\Desktop\Zeina1GP\ai-service
.\.venv\Scripts\python.exe sync_zeina_models.py
```

This copies Module 1 TrOCR, Module 3 MLP, line YOLO, etc. into `models/zeina/`.

### 2. Configure `.env`

```env
OCR_PROVIDER=trocr
OCR_MODE=finetuned
OCR_BATCH_SIZE=8
LINE_DETECTOR=auto
```

Or use auto-pick finetuned when present:

```env
OCR_PROVIDER=local
OCR_MODE=auto
```

### 3. Restart AI service

```bat
restart-ai.bat
```

### 4. Verify `/health`

Expect:

```json
"ocr": {
  "provider": "trocr",
  "active": "finetuned",
  "finetuned_available": true
}
```

---

## B. Ollama local vision OCR

### 1. Install Ollama

- Download: https://ollama.com/download  
- Windows: install, then Ollama usually runs in the tray (port **11434**).

### 2. Pull a vision model

```powershell
ollama pull llama3.2-vision
```

Alternatives: `llava`, `llava:13b`, `moondream` (smaller, faster, less accurate).

### 3. Configure `.env`

```env
OCR_PROVIDER=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=moondream
VISION_FALLBACK_TO_TROCR=1
```

With `VISION_FALLBACK_TO_TROCR=1`, if Ollama fails the app uses **finetuned TrOCR** when weights are present.

### 4. Restart AI service

```bat
restart-ai.bat
```

### 5. Verify `/health`

```json
"ocr": {
  "provider": "ollama",
  "ollama_running": true,
  "model_pulled": true
}
```

### 6. Regrade submissions in the teacher UI

---

## C. Finetuned model *inside* Ollama (advanced)

Ollama does not load PyTorch TrOCR checkpoints directly. To use a **custom finetuned vision LLM** in Ollama you must:

1. Fine-tune a vision model (e.g. LLaVA) on your IAM data in Colab.
2. Export to **GGUF** (or use a published adapter compatible with Ollama).
3. Write a `Modelfile` pointing at the GGUF.
4. Run:

   ```powershell
   ollama create zeina-vision -f Modelfile
   ```

5. Set in `.env`:

   ```env
   OCR_PROVIDER=ollama
   OLLAMA_MODEL=zeina-vision
   ```

Until that exists, use **TrOCR finetuned** (`OCR_PROVIDER=trocr`) for Module 1 in the thesis.

---

## Hardware notes

- **TrOCR finetuned**: GPU recommended; CPU works but slower per line.
- **Ollama `llama3.2-vision`**: ~8GB+ RAM; 16GB+ comfortable; GPU speeds up a lot.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `finetuned_available: false` | Run `sync_zeina_models.py`; check `models/zeina/trocr/model.safetensors` |
| `Cannot reach Ollama` | Start Ollama app or `ollama serve` |
| `model not found` | `ollama pull <OLLAMA_MODEL>` |
| **`requires more system memory (8.x GiB) than is available`** | `llama3.2-vision` needs ~8GB free RAM. Close apps, **or** `ollama pull moondream` and set `OLLAMA_MODEL=moondream`, **or** use `OCR_PROVIDER=trocr` (your finetuned model, no Ollama RAM) |
| UI shows **TrOCR — ollama fallback** | Ollama failed at grade time; TrOCR ran instead. Check `/health` → `runtime_error` |
| Empty / bad OCR on photos | Prefer `trocr` finetuned for exam handwriting; Ollama is general-purpose |
