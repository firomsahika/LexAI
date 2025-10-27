from typing import Dict, List, Tuple
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
import google.generativeai as genai
import math

class GeminiTokenizerWrapper(PreTrainedTokenizerBase):
    """
    Gemini-compatible tokenizer wrapper for Docling's HybridChunker.
    Provides a fake HuggingFace-like tokenizer interface.
    """

    def __init__(
        self,
        model_name: str = "gemini-1.5-flash",
        max_length: int = 1000000,
        api_key: str = None,
        **kwargs
    ):
        super().__init__(model_max_length=max_length, **kwargs)
        if api_key:
            genai.configure(api_key=api_key)
        self.model_name = model_name
        self._vocab_size = 1000000  # fake vocab size
        self._fake_vocab = {str(i): i for i in range(1000)}  # mock vocab for docling

    # ---- Required Methods ----
    def tokenize(self, text: str, **kwargs) -> List[str]:
        """Approximate tokenization (split by spaces)."""
        return text.split()

    def _tokenize(self, text: str) -> List[str]:
        return self.tokenize(text)

    def _convert_token_to_id(self, token: str) -> int:
        return abs(hash(token)) % self._vocab_size

    def _convert_id_to_token(self, index: int) -> str:
        return str(index)

    def get_vocab(self) -> Dict[str, int]:
        return self._fake_vocab

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def __len__(self):
        """Required by HuggingFace base tokenizer."""
        return self.vocab_size

    def save_vocabulary(self, *args) -> Tuple[str]:
        return ()

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls(*args, **kwargs)

    # ---- Gemini-Specific ----
    def estimate_tokens(self, text: str) -> int:
        """Estimate Gemini token count based on word length."""
        word_count = len(text.split())
        return math.ceil(word_count / 0.75)  # ≈1 token per 0.75 words

    def count_tokens_api(self, text: str) -> int:
        """Optionally use Gemini API to count tokens."""
        try:
            model = genai.GenerativeModel(self.model_name)
            count = model.count_tokens(text)
            return count.total_tokens
        except Exception:
            return self.estimate_tokens(text)
