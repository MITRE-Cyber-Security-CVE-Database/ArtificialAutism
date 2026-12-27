from open_mythos.main import (
    ACTHalting,
    Expert,
    GQAttention,
    LoRAAdapter,
    LTIInjection,
    MLAttention,
    MoEFFN,
    MythosConfig,
    OpenMythos,
    RecurrentBlock,
    RMSNorm,
    TransformerBlock,
    apply_rope,
    loop_index_embedding,
    precompute_rope_freqs,
)
from open_mythos.tokenizer import MythosTokenizer
from open_mythos.variants import (
    mythos_1b,
    mythos_1t,
    mythos_3b,
    mythos_10b,
    mythos_50b,
    mythos_100b,
    mythos_500b,
)

__all__ = [
    "MythosConfig",
    "RMSNorm",
    "GQAttention",
    "MLAttention",
    "Expert",
    "MoEFFN",
    "LoRAAdapter",
    "TransformerBlock",
    "LTIInjection",
    "ACTHalting",
    "RecurrentBlock",
    "OpenMythos",
    "precompute_rope_freqs",
    "apply_rope",
    "loop_index_embedding",
    "mythos_1b",
    "mythos_3b",
    "mythos_10b",
    "mythos_50b",
    "mythos_100b",
    "mythos_500b",
    "mythos_1t",
    "load_tokenizer",
    "get_vocab_size",
    "MythosTokenizer",
]


def load_tokenizer(model_id: str = "openai/gpt-oss-20b") -> MythosTokenizer:
    """Load the tokenizer advertised by this package's public exports."""
    return MythosTokenizer(model_id)


def get_vocab_size(model_id: str = "openai/gpt-oss-20b") -> int:
    """Return the vocabulary size of the default or requested tokenizer."""
    return load_tokenizer(model_id).vocab_size
