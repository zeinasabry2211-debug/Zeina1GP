"""
Local training script (same logic as Colab notebook).
Prefer Colab with GPU; on Windows: .venv\\Scripts\\python scripts\\train_stsb_bert.py
"""

from __future__ import annotations

import math
import zipfile
from pathlib import Path

from datasets import load_dataset
from sentence_transformers import InputExample, SentenceTransformer
from torch.utils.data import DataLoader

try:
    from sentence_transformers.sentence_transformer.evaluation import EmbeddingSimilarityEvaluator
    from sentence_transformers.sentence_transformer.losses import CosineSimilarityLoss
    from sentence_transformers.sentence_transformer.modules import Pooling, Transformer
except ImportError:
    from sentence_transformers import losses, models
    from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator

    CosineSimilarityLoss = losses.CosineSimilarityLoss
    Transformer = models.Transformer
    Pooling = models.Pooling

AI_ROOT = Path(__file__).resolve().parents[1]
EXPORT_DIR = AI_ROOT / "models" / "zeina" / "sts_bert"
ZIP_PATH = AI_ROOT / "models" / "zeina" / "zeina_sts_bert.zip"

BERT_BASE = "bert-base-uncased"
EPOCHS = 4
TRAIN_BATCH_SIZE = 16
WARMUP_STEPS = 100


def load_stsb_examples(split: str) -> list[InputExample]:
    ds = load_dataset("glue", "stsb", split=split)
    examples = []
    for row in ds:
        score = float(row["label"])
        if score < 0:
            continue
        norm = score / 5.0
        examples.append(
            InputExample(
                texts=[row["sentence1"], row["sentence2"]],
                label=norm,
            )
        )
    return examples


def main() -> None:
    print("Building Siamese BERT-base bi-encoder...")
    word = Transformer(BERT_BASE)
    pool = Pooling(
        word.get_word_embedding_dimension(),
        pooling_mode_mean_tokens=True,
    )
    model = SentenceTransformer(modules=[word, pool])

    train_examples = load_stsb_examples("train")
    val_examples = load_stsb_examples("validation")
    print(f"STS-B train pairs: {len(train_examples)}, val: {len(val_examples)}")

    train_loader = DataLoader(train_examples, shuffle=True, batch_size=TRAIN_BATCH_SIZE)
    train_loss = CosineSimilarityLoss(model)

    evaluator = EmbeddingSimilarityEvaluator.from_input_examples(
        val_examples, name="sts-b-dev"
    )

    steps = math.ceil(len(train_examples) / TRAIN_BATCH_SIZE) * EPOCHS
    print(f"Training {EPOCHS} epochs (~{steps} steps)...")
    model.fit(
        train_objectives=[(train_loader, train_loss)],
        evaluator=evaluator,
        epochs=EPOCHS,
        warmup_steps=min(WARMUP_STEPS, steps // 10),
        output_path=str(EXPORT_DIR),
        save_best_model=True,
        show_progress_bar=True,
    )

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(EXPORT_DIR))
    print(f"Saved to {EXPORT_DIR}")

    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in EXPORT_DIR.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(EXPORT_DIR))
    print(f"Zip: {ZIP_PATH}")
    print("Restart ai-service; /health grading.active should be stsb_bert")


if __name__ == "__main__":
    main()
