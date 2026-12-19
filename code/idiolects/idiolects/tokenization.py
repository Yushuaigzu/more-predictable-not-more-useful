"""Match each serving tokenizer, including Ministral's native Tekken tokenizer."""
from functools import lru_cache
from pathlib import Path
import threading

from . import config

_LOAD_LOCK = threading.RLock()


class NativeMistral:
    def __init__(self, path):
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        self.mistral = MistralTokenizer.from_file(str(path))
        self.base = self.mistral.instruct_tokenizer.tokenizer

    def encode(self, text, add_special_tokens=False, **kwargs):
        return self.base.encode(text, bos=add_special_tokens, eos=False)

    def decode(self, ids, **kwargs):
        return self.base.decode(list(ids))

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **kwargs):
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        if not tokenize:
            raise NotImplementedError("Use native chat token IDs directly")
        return self.mistral.encode_chat_completion(ChatCompletionRequest(messages=messages)).tokens


def tokenizer(mid):
    model = config.models()[mid]
    path, revision = config.tokenizer_source(mid)
    native = "--tokenizer-mode mistral" in model.get("vllm_args", "")
    # Transformers lazy module imports are not safe when several workers
    # initialize AutoTokenizer at once. Load once, then share read-only encoders.
    with _LOAD_LOCK:
        return _load(path, revision, native)


@lru_cache(maxsize=None)
def _load(path, revision, native):
    if native:
        tekken = Path(path) / "tekken.json"
        if not tekken.exists():
            from huggingface_hub import hf_hub_download
            tekken = Path(hf_hub_download(path, "tekken.json", revision=revision))
        return NativeMistral(tekken)
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, revision=revision)


def chat_tokens(mid, messages):
    m = config.models()[mid]
    return tokenizer(mid).apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               **m.get("chat_kwargs", {}))
