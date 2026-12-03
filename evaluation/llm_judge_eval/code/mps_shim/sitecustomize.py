"""Evaluation-environment shim (Mac only): bound the number of tensor shapes seen by PyTorch-MPS.

PyTorch's MPS backend compiles and caches a graph per input shape. Encoding tens of thousands of variable-length
snippets (STORM's local reranker) therefore grows driver memory until "MPS backend out of memory". Padding tokenizer
batches to a multiple of SS_PAD_MULTIPLE tokens bounds the shapes; attention masks make the outputs equivalent, so the
system's behaviour is unchanged (production runs on Linux without MPS). Active only when SS_PAD_MULTIPLE is set.
"""
import os

if os.environ.get("SS_PAD_MULTIPLE"):
    try:
        import transformers.tokenization_utils_base as _tub

        _mult = int(os.environ["SS_PAD_MULTIPLE"])
        _orig_call = _tub.PreTrainedTokenizerBase.__call__

        def _padded_call(self, *args, **kwargs):
            if kwargs.get("padding") in (True, "longest") and not kwargs.get("pad_to_multiple_of"):
                kwargs["pad_to_multiple_of"] = _mult
            return _orig_call(self, *args, **kwargs)

        _tub.PreTrainedTokenizerBase.__call__ = _padded_call
    except Exception:  # never break the run because of the shim
        pass
