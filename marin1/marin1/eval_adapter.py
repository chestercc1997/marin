"""Pinned lm-eval interface; importing this module is evaluation-only."""
from lm_eval.api.model import LM

from .eval_model import NativeScorer


class MarinLM(LM):
    def __init__(self, model, tokenizer, **kwargs):
        super().__init__()
        self.scorer = NativeScorer(model, tokenizer, **kwargs)
        self.tokenizer = tokenizer

    @property
    def tokenizer_name(self):
        return "marin1_llama3_1"

    def loglikelihood(self, requests, **kwargs):
        return self.scorer.loglikelihood([request.args for request in requests])

    def loglikelihood_rolling(self, requests, **kwargs):
        raise NotImplementedError("Use the separate Paloma evaluator for held-out loss")

    def generate_until(self, requests, **kwargs):
        raise NotImplementedError("The three historical suites use loglikelihood, including Arithmetic")
