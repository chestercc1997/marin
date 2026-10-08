"""Exercise actual text-evaluation imports before marking an environment ready."""
import argparse
import importlib.metadata
import json
import os
import sys
from pathlib import Path

import torch

from .eval_model import ROOT, sha256
from .train import atomic_json


def environment_identity():
    return {
        'requirements_sha256': sha256(ROOT / 'requirements-eval.txt'),
        'harness_source_sha256': sha256(ROOT / 'evaluation/HARNESS_SOURCE.json'),
        'harness_files_sha256': sha256(ROOT / 'evaluation/HARNESS_FILES.json'),
        'preflight_sha256': sha256(Path(__file__)),
        'python_version': sys.version,
        'torch_version': torch.__version__,
        'cuda_version': torch.version.cuda,
    }


def check():
    # These lazy imports reach the failing path; importing lm_eval alone does not.
    from transformers import AutoTokenizer, LlamaForCausalLM
    from peft import PeftModel
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager
    from .evaluate import verify_harness
    from .eval_adapter import MarinLM
    from .config import ModelConfig
    from .model import MarinCausalLM
    from .eval_paloma import evaluate_tokens, tokenize_paloma
    import numpy as np

    harness = verify_harness()
    tokenizer = AutoTokenizer.from_pretrained(os.environ.get('MARIN1_TOKENIZER', str(ROOT / 'evaluation/tokenizer')), local_files_only=True)
    source = json.loads((ROOT / 'evaluation/PALOMA_SOURCE.json').read_text())
    tokens = tokenize_paloma(Path(os.environ.get('MARIN1_PALOMA_ROOT', str(ROOT / 'evaluation/paloma_c4_en'))), tokenizer, source)
    # This is a CPU runtime probe, never a model-quality measurement.
    torch.set_num_threads(1)
    for variant in ('baseline', 'vertikv'):
        model = MarinCausalLM(ModelConfig(vocab_size=len(tokenizer), sequence_length=8,
            hidden_size=8, intermediate_size=16, num_layers=1, num_heads=2, num_kv_heads=2,
            variant=variant, activation_checkpointing=False)).eval()
        result = evaluate_tokens(model, tokens[:8], eos_token_id=tokenizer.eos_token_id, precision='fp32')
        scores = MarinLM(model, tokenizer, precision='fp32').scorer.loglikelihood([('A', ' B')])
        if not np.isfinite(result['paloma_c4_en_loss']) or not np.isfinite(scores[0][0]):
            raise ValueError('non-finite evaluation runtime probe')
    TaskManager()
    return dict(environment_identity(), state='EVAL_ENVIRONMENT_READY', harness=harness,
        versions={name: importlib.metadata.version(name) for name in
                  ('transformers', 'tokenizers', 'datasets', 'accelerate', 'peft', 'lm_eval')},
        paloma_tokens=len(tokens), paloma_4096_blocks=len(tokens) // 4096,
        paloma_token_stream_sha256=__import__('hashlib').sha256(tokens.tobytes()).hexdigest(),
        scope='CPU imports, tokenizer, pinned Paloma data, baseline/VertiKV scoring; no formal model metrics')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = check()
    if args.output:
        atomic_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
