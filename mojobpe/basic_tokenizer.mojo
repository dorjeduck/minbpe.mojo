from .base import (
    build_vocab,
    byte_ids,
    encode_bytes,
    get_stats,
    load_model,
    merge,
    most_frequent,
    print_merge,
    save_model,
)
from .tokenizer import Tokenizer


struct BasicTokenizer(Tokenizer):
    """Minimal (byte-level) Byte Pair Encoding tokenizer.

    A faithful port of minbpe's BasicTokenizer. `FastBasicTokenizer` gives the
    same results faster.
    """

    var merges: Dict[Tuple[Int, Int], Int]
    var pattern: String
    var special_tokens: Dict[String, Int]
    var vocab: Dict[Int, List[UInt8]]

    def __init__(out self) raises:
        # default: vocab size of 256 (all bytes), no merges, no patterns
        self.merges = {}
        self.pattern = ""
        self.special_tokens = {}
        self.vocab = build_vocab(self.merges, self.special_tokens)

    def clear(mut self) raises:
        self.merges.clear()
        self.vocab = build_vocab(self.merges, self.special_tokens)

    def get_split_pattern(self) -> String:
        return self.pattern

    def train(
        mut self, text: String, vocab_size: Int, verbose: Bool = False
    ) raises -> None:
        debug_assert(vocab_size >= 256, "vocab size too small (<256)")
        var num_merges = vocab_size - 256

        # input text preprocessing
        var ids = byte_ids(text)

        # iteratively merge the most common pairs to create new tokens
        var merges = Dict[Tuple[Int, Int], Int]()
        var vocab = build_vocab({}, {})
        for i in range(num_merges):
            # count up the number of times every consecutive pair appears
            var stats = Dict[Tuple[Int, Int], Int]()
            get_stats(ids, stats)
            # find the pair with the highest count
            var pair = most_frequent(stats)
            # mint a new token: assign it the next available id
            var idx = 256 + i
            # replace all occurrences of pair in ids with idx
            ids = merge(ids, pair, idx)
            # save the merge
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]].copy()
            # prints
            if verbose:
                print_merge(
                    i + 1, num_merges, pair, idx, vocab[idx], stats[pair]
                )

        # save struct variables
        self.merges = merges^  # used in encode()
        self.vocab = vocab^  # used in decode()

    def decode(mut self, ids: List[Int]) raises -> String:
        # given ids (list of integers), return Mojo string
        var text_bytes = List[UInt8]()
        for idx in ids:
            if idx not in self.vocab:
                raise Error("invalid token id: ", idx)
            text_bytes.extend(Span(self.vocab[idx]))
        return String(from_utf8_lossy=Span(text_bytes))

    def encode(mut self, text: String) raises -> List[Int]:
        # given a string text, return the token ids
        return encode_bytes(byte_ids(text), self.merges)

    def save(self, file_prefix: String) raises -> None:
        """Write `file_prefix` + ".model", the file `load` reads back."""
        save_model(file_prefix, self.pattern, self.special_tokens, self.merges)

    def load(mut self, file_prefix: String) raises -> None:
        """Inverse of save(): reads `file_prefix` + ".model"."""
        load_model(file_prefix, self.pattern, self.special_tokens, self.merges)
        self.vocab = build_vocab(self.merges, self.special_tokens)
