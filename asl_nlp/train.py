"""Fine-tune flan-t5-small on synthetic gloss/English pairs.

    python -m asl_nlp.train                # about 30 minutes on a laptop CPU, a few minutes on a GPU

The checkpoint is written to ``data/nlp/t5-asl`` (ignored by git because of its size)
and is picked up automatically by ``asl_nlp.refine``.
"""

import argparse
import json
import random
import time
from pathlib import Path

from .data import load_eval, synthetic_pairs
from .t5 import CHECKPOINT, PRETRAINED, encode


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pairs", type=int, default=6000, help="unique synthetic training pairs")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--rate", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base", default=PRETRAINED)
    parser.add_argument("--out", type=Path, default=CHECKPOINT)
    args = parser.parse_args(arguments)

    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration, get_linear_schedule_with_warmup

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = synthetic_pairs(args.pairs + 300, args.seed)
    held = {" ".join(item["glosses"]).upper() for item in load_eval()}
    pairs = [pair for pair in pairs if pair[0] not in held]  # keep evaluation inputs unseen
    validation, training = pairs[:300], pairs[300:]
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = T5ForConditionalGeneration.from_pretrained(args.base).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.rate, weight_decay=0.01)
    steps = args.epochs * ((len(training) + args.batch - 1) // args.batch)
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.05 * steps), steps)

    def batch_tensors(batch):
        inputs = tokenizer([encode(g.split()) for g, _ in batch], return_tensors="pt", padding=True)
        labels = tokenizer([t for _, t in batch], return_tensors="pt", padding=True).input_ids
        labels[labels == tokenizer.pad_token_id] = -100
        return {**{k: v.to(device) for k, v in inputs.items()}, "labels": labels.to(device)}

    def validation_loss():
        model.eval()
        total = 0.0
        with torch.no_grad():
            for start in range(0, len(validation), 64):
                chunk = validation[start:start + 64]
                total += model(**batch_tensors(chunk)).loss.item() * len(chunk)
        model.train()
        return total / len(validation)

    history, started = [], time.time()
    model.train()
    for epoch in range(1, args.epochs + 1):
        random.shuffle(training)
        running = 0.0
        for start in range(0, len(training), args.batch):
            batch = training[start:start + args.batch]
            loss = model(**batch_tensors(batch)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            running += loss.item() * len(batch)
        record = {"epoch": epoch, "train_loss": round(running / len(training), 4),
                  "validation_loss": round(validation_loss(), 4), "minutes": round((time.time() - started) / 60, 1)}
        history.append(record)
        print(json.dumps(record), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    (args.out / "training.json").write_text(json.dumps(
        {"base": args.base, "pairs": len(training), "validation_pairs": len(validation), "epochs": args.epochs,
         "batch": args.batch, "learning_rate": args.rate, "seed": args.seed, "device": device,
         "history": history}, indent=2))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
