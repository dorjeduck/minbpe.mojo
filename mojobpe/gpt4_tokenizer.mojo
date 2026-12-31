from std.python import Python

from .base import build_vocab
from .regex_tokenizer import RegexTokenizer
from .standards import GPT4_SPECIAL_TOKENS, GPT4_SPLIT_PATTERN
from .tokenizer import Tokenizer


def bpe(
    mergeable_ranks: Dict[String, Int], token: String, max_rank: Int
) raises -> List[String]:
    """Helper function used in `recover_merges` to reconstruct the merge forest.
    """
    var parts = List[String]()
    for byte in token.codepoints():
        parts.append(String(byte))
    while True:
        var min_idx = -1
        var min_rank = max_rank
        for i in range(len(parts) - 1):
            var rank = mergeable_ranks.get(parts[i] + parts[i + 1], max_rank)
            if rank < min_rank:
                min_idx = i
                min_rank = rank
        if min_idx < 0:
            break
        parts[min_idx] = parts[min_idx] + parts[min_idx + 1]
        _ = parts.pop(min_idx + 1)
    return parts^


def recover_merges(
    mergeable_ranks: Dict[String, Int]
) raises -> Dict[Tuple[Int, Int], Int]:
    # the `merges` are already the byte sequences in their merged state.
    # so we have to recover the original pairings. We can do this by doing
    # a small BPE training run on all the tokens, in their order.
    # also see https://github.com/openai/tiktoken/issues/60
    # also see https://github.com/karpathy/minbpe/issues/11#issuecomment-1950805306
    var merges = Dict[Tuple[Int, Int], Int]()
    for item in mergeable_ranks.items():
        if len(item.key.codepoints()) == 1:
            continue  # skip raw bytes
        var pair = bpe(mergeable_ranks, item.key, max_rank=item.value)
        if len(pair) != 2:
            raise Error("cannot recover the merge of GPT-4 token ", item.value)
        # recover the integer ranks of the pair
        var ix0 = mergeable_ranks[pair[0]]
        var ix1 = mergeable_ranks[pair[1]]
        merges[(ix0, ix1)] = item.value
    return merges^


def unshuffle(idx: Int, inverse_byte_shuffle: List[Int]) -> Int:
    """The byte value of a single-byte token, any other id as it is."""
    return inverse_byte_shuffle[idx] if 0 <= idx < 256 else idx


struct GPT4Tokenizer[ALLOWED_SPECIAL: String = "all"](Tokenizer):
    """Lightweight wrapper on RegexTokenizer that matches GPT-4's tokenizer.

    Note that this is a pretrained tokenizer: it takes its merges from the
    `cl100k_base` encoding of tiktoken, which downloads them on first use.

    A port of minbpe's GPT4Tokenizer. `FastGPT4Tokenizer` gives the same results
    faster.
    """

    var regex_tokenizer: RegexTokenizer[
        GPT4_SPLIT_PATTERN, Self.ALLOWED_SPECIAL
    ]

    # For some reason, the tokens corresponding to individual bytes are permuted
    # in a different order. minbpe overrides a method of RegexTokenizer to
    # permute the bytes of the text before encoding them. Mojo has no class
    # inheritance, so here the wrapped tokenizer works on plain byte values and
    # only the ids going in and out are permuted. The result is the same.
    var byte_shuffle: List[Int]
    var inverse_byte_shuffle: List[Int]

    def __init__(out self) raises:
        self.byte_shuffle = List[Int](length=256, fill=0)
        self.inverse_byte_shuffle = List[Int](length=256, fill=0)

        # get the official tokenizer and its merges
        var tiktoken = Python.import_module("tiktoken")
        var enc = tiktoken.get_encoding("cl100k_base")
        # a Mojo string cannot hold arbitrary bytes, so each byte of a token
        # becomes the codepoint of the same value, which is what latin-1 does
        var mergeable_ranks = Dict[String, Int]()
        for item in enc._mergeable_ranks.items():
            mergeable_ranks[String(item[0].decode("latin-1"))] = Int(py=item[1])

        for i in range(256):
            self.byte_shuffle[i] = mergeable_ranks[chr(i)]
            self.inverse_byte_shuffle[self.byte_shuffle[i]] = i

        # the merges are those of gpt4, but we have to recover them
        var tokenizer = RegexTokenizer[
            GPT4_SPLIT_PATTERN, Self.ALLOWED_SPECIAL
        ]()
        for item in recover_merges(mergeable_ranks).items():
            var pair = (
                unshuffle(item.key[0], self.inverse_byte_shuffle),
                unshuffle(item.key[1], self.inverse_byte_shuffle),
            )
            tokenizer.merges[pair] = item.value
        # reconstruct the vocab from the merges
        tokenizer.vocab = build_vocab(tokenizer.merges, {})
        # finally register the special tokens
        tokenizer.register_special_tokens(GPT4_SPECIAL_TOKENS)
        self.regex_tokenizer = tokenizer^

    def _shuffle(self, var ids: List[Int]) -> List[Int]:
        for i in range(len(ids)):
            if ids[i] < 256:
                ids[i] = self.byte_shuffle[ids[i]]
        return ids^

    def get_split_pattern(self) -> String:
        return self.regex_tokenizer.get_split_pattern()

    def encode_ordinary(mut self, text: String) raises -> List[Int]:
        """Encoding that ignores any special tokens."""
        return self._shuffle(self.regex_tokenizer.encode_ordinary(text))

    def encode(mut self, text: String) raises -> List[Int]:
        """Encoding that handles special tokens as `ALLOWED_SPECIAL` says."""
        return self._shuffle(self.regex_tokenizer.encode(text))

    def decode(mut self, ids: List[Int]) raises -> String:
        # we have to un-permute the single-byte ids before we decode
        var unshuffled = List[Int]()
        for idx in ids:
            unshuffled.append(unshuffle(idx, self.inverse_byte_shuffle))
        return self.regex_tokenizer.decode(unshuffled)

    # this is a pretrained tokenizer, it is not intended to be trained,
    # and just as in minbpe it cannot be saved or loaded either

    def train(
        mut self, text: String, vocab_size: Int, verbose: Bool = False
    ) raises -> None:
        raise Error("GPT4Tokenizer cannot be trained.")

    def clear(mut self) raises:
        raise Error("GPT4Tokenizer cannot be cleared.")

    def save(self, file_prefix: String) raises -> None:
        raise Error("GPT4Tokenizer cannot be saved.")

    def load(mut self, file_prefix: String) raises -> None:
        raise Error("GPT4Tokenizer cannot be loaded.")
