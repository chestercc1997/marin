"""Paloma C4-en validation with the historical 4096-token packed-block protocol."""
from __future__ import annotations

import argparse
import os
import gzip
import json
import math
import importlib.metadata
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .eval_model import ROOT, load_model, sha256
from .train import atomic_json


def tokenize_paloma(raw_root, tokenizer, source):
    tokens = []
    probe = tokenizer.encode("hi there")
    add_bos = tokenizer.bos_token_id is not None and probe[0] != tokenizer.bos_token_id
    add_eos = tokenizer.eos_token_id is not None and probe[-1] != tokenizer.eos_token_id
    for name, digest in sorted(source["raw_files"].items()):
        path = raw_root / name
        if sha256(path) != digest:
            raise ValueError(f"Paloma raw shard checksum mismatch: {path}")
        with gzip.open(path, "rt") as stream:
            for line in stream:
                document = json.loads(line)
                text = document["text"]
                if add_bos:
                    text = tokenizer.bos_token + " " + text
                if add_eos:
                    text += " " + tokenizer.eos_token
                ids = tokenizer.encode(text)
                tokens.extend(ids)
    return np.asarray(tokens, dtype=np.uint32)


@torch.inference_mode()
def evaluate_tokens(model, tokens, *, eos_token_id, batch_size=1, limit=None, precision="bf16"):
    length = model.config.sequence_length
    total_blocks = len(tokens) // length
    blocks = min(total_blocks, limit) if limit is not None else total_blocks
    if blocks < 1 or batch_size < 1:
        raise ValueError("Paloma requires at least one complete sequence and positive batch size")
    device = next(model.parameters()).device
    loss_sum = 0.0
    for start in range(0, blocks, batch_size):
        count = min(batch_size, blocks - start)
        batch = torch.tensor(np.asarray(tokens[start * length:(start + count) * length], dtype=np.int64).reshape(count, length), device=device)
        boundaries = torch.zeros_like(batch)
        boundaries[:, 1:] = (batch[:, :-1] == eos_token_id).long()
        segments = boundaries.cumsum(-1)
        with torch.autocast(device.type, dtype=torch.bfloat16,
                            enabled=precision == "bf16" and device.type == "cuda"):
            logits = model(batch, segment_ids=segments).logits
        # Levanter masks the final token of every packed 4096-token block.
        loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                               batch[:, 1:].reshape(-1), reduction="sum")
        loss_sum += float(loss)
    scored_tokens = blocks * (length - 1)
    value = loss_sum / scored_tokens
    return {"paloma_c4_en_loss": value, "perplexity": math.exp(value),
            "sequence_count": blocks, "available_sequences": total_blocks,
            "sequence_length": length, "scored_tokens": scored_tokens,
            "discarded_tail_tokens": len(tokens) % length}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path(os.environ.get('MARIN1_TOKENIZER', ROOT / 'evaluation/tokenizer')))
    parser.add_argument("--raw-root", type=Path, default=Path(os.environ.get('MARIN1_PALOMA_ROOT', ROOT / 'evaluation/paloma_c4_en')))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--limit", type=int, help="maximum sequences, diagnostic only")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    return evaluate_checkpoint(args)


def evaluate_checkpoint(args, model=None, metadata=None, tokenizer=None):
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    source = json.loads((ROOT / "evaluation/PALOMA_SOURCE.json").read_text())
    tokens = tokenize_paloma(args.raw_root, tokenizer, source)
    if model is None:
        model, metadata = load_model(args.checkpoint, args.device, allow_partial=args.allow_partial)
    if len(tokenizer) != model.config.vocab_size:
        raise ValueError("tokenizer vocabulary differs from checkpoint")
    contract = {
        'model': metadata, 'precision': args.precision, 'limit': args.limit,
        'batch_size': args.batch_size, 'source': source,
        'tokenizer_sha256': sha256(args.tokenizer / 'tokenizer.json'),
        'tokenizer_config_sha256': sha256(args.tokenizer / 'tokenizer_config.json'),
        'token_stream_sha256': __import__('hashlib').sha256(tokens.tobytes()).hexdigest(),
        'code_sha256': {name: sha256(ROOT / 'marin1' / name) for name in
                       ('eval_paloma.py', 'eval_model.py', 'model.py')},
        'versions': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'tokenizers')},
    }
    state = 'COMPLETE_LIMITED' if args.limit is not None or metadata['partial_checkpoint'] else 'COMPLETE'
    if args.output.exists():
        saved = json.loads(args.output.read_text())
        if saved.get('evaluation_contract') != contract:
            raise ValueError(f'Paloma evaluation contract changed; choose a new output path: {args.output}')
        expected_blocks = len(tokens) // model.config.sequence_length
        if args.limit is not None:
            expected_blocks = min(expected_blocks, args.limit)
        if (saved.get('state') != state or saved.get('model') != metadata
                or saved.get('sequence_count') != expected_blocks
                or saved.get('scored_tokens') != expected_blocks * (model.config.sequence_length - 1)
                or not math.isfinite(saved.get('paloma_c4_en_loss', float('nan')))
                or not math.isfinite(saved.get('perplexity', float('nan')))):
            raise ValueError(f'invalid completed Paloma report: {args.output}')
        print(json.dumps({'state': 'REUSED_COMPLETE_PALOMA', 'report': str(args.output)}), flush=True)
        return 0
    result = evaluate_tokens(model, tokens, eos_token_id=tokenizer.eos_token_id,
                             batch_size=args.batch_size, limit=args.limit, precision=args.precision)
    result.update({"state": state, 'evaluation_contract': contract,
                   "model": metadata, "dataset_commit": source["resolved_commit"],
                   "metric": "eval/paloma/c4_en/loss", "precision": args.precision,
                   "tokenizer_sha256": sha256(args.tokenizer / "tokenizer.json"),
                   "token_stream_sha256": __import__("hashlib").sha256(tokens.tobytes()).hexdigest(),
                   "raw_files": source["raw_files"], "limit": args.limit,
                   "protocol": "Levanter BatchTokenizer BOS/EOS with space separators; complete blocks; EOS attention boundaries; mask last token"})
    atomic_json(args.output, result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
