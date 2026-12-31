from std.python import Python, PythonObject

from .fast_regex_tokenizer import FastRegexTokenizer
from .standards import GPT4_SPECIAL_TOKENS, GPT4_SPLIT_PATTERN
from .tokenizer import Tokenizer
from .utils import MergeRule


struct FastGPT4Tokenizer[ALLOWED_SPECIAL: String = "all"](Tokenizer):
    """Lightweight wrapper on FastRegexTokenizer that matches GPT-4's tokenizer.

    Note that this is a pretrained tokenizer: it takes its merges from the
    `cl100k_base` encoding of tiktoken, which downloads them on first use.
    """

    var regex_tokenizer: FastRegexTokenizer[
        GPT4_SPLIT_PATTERN, Self.ALLOWED_SPECIAL
    ]

    # For some reason, GPT-4 numbers the 256 single-byte tokens in a different
    # order than their byte values. minbpe permutes the bytes of the text before
    # encoding them; here the wrapped tokenizer works on plain byte values and
    # only the ids going in and out are renumbered. The result is the same, and
    # FastRegexTokenizer need not know about it.
    var byte_shuffle: List[Int]
    var inverse_byte_shuffle: List[Int]

    def __init__(out self) raises:
        self.regex_tokenizer = {}
        self.byte_shuffle = List[Int](length=256, fill=0)
        self.inverse_byte_shuffle = List[Int](length=256, fill=0)

        # get the official tokenizer and its merges
        var tiktoken = Python.import_module("tiktoken")
        var enc = tiktoken.get_encoding("cl100k_base")
        self._recover_merges(enc._mergeable_ranks)
        self.regex_tokenizer.register_special_tokens(GPT4_SPECIAL_TOKENS)

    def _recover_merges(mut self, mergeable_ranks: PythonObject) raises:
        """Turn tiktoken's merged byte sequences back into merge rules.

        A token was formed by merging what the rules before it make of its
        bytes. So going through the tokens in the order of their ranks, applying
        the rules recovered so far leaves exactly the pair to merge.
        See also https://github.com/openai/tiktoken/issues/60
        """
        var builtins = Python.import_module("builtins")
        var tokens = builtins.sorted(mergeable_ranks, key=mergeable_ranks.get)

        for rank in range(len(tokens)):
            # latin-1 maps every byte to the codepoint of the same value
            var ids = List[Int]()
            for byte in String(tokens[rank].decode("latin-1")).codepoints():
                ids.append(Int(byte.to_u32()))

            if rank < 256:
                self.byte_shuffle[ids[0]] = rank
                self.inverse_byte_shuffle[rank] = ids[0]
                continue

            self.regex_tokenizer.merge_manager.apply_rules(ids)
            if len(ids) != 2:
                raise Error("cannot recover the merge of GPT-4 token ", rank)
            var rule = MergeRule(ids[0], ids[1], rank)
            self.regex_tokenizer.merge_manager.add_rule(rule)
            _ = self.regex_tokenizer.vocab_manager.add_token(rule)

    def get_split_pattern(self) -> String:
        return self.regex_tokenizer.get_split_pattern()

    def encode_ordinary(mut self, text: String) raises -> List[Int]:
        """Encoding that ignores any special tokens."""
        return self._shuffle(self.regex_tokenizer.encode_ordinary(text))

    def encode(mut self, text: String) raises -> List[Int]:
        """Encoding that handles special tokens as `ALLOWED_SPECIAL` says."""
        return self._shuffle(self.regex_tokenizer.encode(text))

    def _shuffle(self, var ids: List[Int]) -> List[Int]:
        for i in range(len(ids)):
            if ids[i] < 256:
                ids[i] = self.byte_shuffle[ids[i]]
        return ids^

    def decode(mut self, ids: List[Int]) raises -> String:
        # we have to un-permute the single-byte ids before we decode
        var unshuffled = ids.copy()
        for i in range(len(unshuffled)):
            if 0 <= unshuffled[i] < 256:
                unshuffled[i] = self.inverse_byte_shuffle[unshuffled[i]]
        return self.regex_tokenizer.decode(unshuffled)

    # this is a pretrained tokenizer, it is not intended to be trained,
    # and just as in minbpe it cannot be saved or loaded either

    def train(
        mut self, text: String, vocab_size: Int, verbose: Bool = False
    ) raises -> None:
        raise Error("FastGPT4Tokenizer cannot be trained.")

    def clear(mut self) raises:
        raise Error("FastGPT4Tokenizer cannot be cleared.")

    def save(self, file_prefix: String) raises -> None:
        raise Error("FastGPT4Tokenizer cannot be saved.")

    def load(mut self, file_prefix: String) raises -> None:
        raise Error("FastGPT4Tokenizer cannot be loaded.")
