from std.python import Python, PythonObject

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
from .standards import GPT4_SPLIT_PATTERN
from .tokenizer import Tokenizer


struct RegexTokenizer[
    PATTERN: String = GPT4_SPLIT_PATTERN, ALLOWED_SPECIAL: String = "all"
](Tokenizer):
    """Minimal (byte-level) Byte Pair Encoding tokenizer.

    Unlike BasicTokenizer:
    - RegexTokenizer handles an optional regex splitting pattern.
    - RegexTokenizer handles optional special tokens.

    A faithful port of minbpe's RegexTokenizer. `FastRegexTokenizer` gives the
    same results faster.
    """

    var merges: Dict[Tuple[Int, Int], Int]
    var pattern: String
    var special_tokens: Dict[String, Int]
    var inverse_special_tokens: Dict[Int, String]
    var vocab: Dict[Int, List[UInt8]]

    var regex: PythonObject
    var compiled_pattern: PythonObject

    def __init__(out self) raises:
        self.merges = {}
        self.pattern = Self.PATTERN
        self.special_tokens = {}
        self.inverse_special_tokens = {}
        self.vocab = build_vocab(self.merges, self.special_tokens)
        self.regex = Python.import_module("regex")
        self.compiled_pattern = self.regex.compile(Self.PATTERN)

    def clear(mut self) raises:
        """Drop everything learned by `train`, keeping the split pattern."""
        self.merges.clear()
        self.special_tokens.clear()
        self.inverse_special_tokens.clear()
        self.vocab = build_vocab(self.merges, self.special_tokens)

    def set_pattern(mut self, pattern: String) raises -> None:
        self.pattern = pattern
        self.compiled_pattern = self.regex.compile(pattern)

    def get_split_pattern(self) -> String:
        return self.pattern

    def train(
        mut self, text: String, vocab_size: Int, verbose: Bool = False
    ) raises -> None:
        debug_assert(vocab_size >= 256, "vocab size too small (<256)")
        var num_merges = vocab_size - 256

        # split the text up into text chunks
        var text_chunks = self.regex.findall(self.compiled_pattern, text)

        # input text preprocessing
        var ids = List[List[Int]]()
        for chunk in text_chunks:
            ids.append(byte_ids(String(chunk)))

        # iteratively merge the most common pairs to create new tokens
        var merges = Dict[Tuple[Int, Int], Int]()
        var vocab = build_vocab({}, {})
        for i in range(num_merges):
            # count the number of times every consecutive pair appears
            var stats = Dict[Tuple[Int, Int], Int]()
            for chunk_ids in ids:
                # passing in stats will update it in place, adding up counts
                get_stats(chunk_ids, stats)
            # find the pair with the highest count
            var pair = most_frequent(stats)
            # mint a new token: assign it the next available id
            var idx = 256 + i
            # replace all occurrences of pair in ids with idx
            var merged = List[List[Int]]()
            for chunk_ids in ids:
                merged.append(merge(chunk_ids, pair, idx))
            ids = merged^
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

    def register_special_tokens(mut self, special_tokens_str: String) raises:
        # special_tokens_str is a Python dictionary of str -> int
        # example: "{'<|endoftext|>': 100257}"
        self.special_tokens.clear()
        self.inverse_special_tokens.clear()
        var special_tokens = Python.import_module("ast").literal_eval(
            special_tokens_str
        )
        for item in special_tokens.items():
            self.special_tokens[String(item[0])] = Int(py=item[1])
            self.inverse_special_tokens[Int(py=item[1])] = String(item[0])

    def decode(mut self, ids: List[Int]) raises -> String:
        # given ids (list of integers), return Mojo string
        var text_bytes = List[UInt8]()
        for idx in ids:
            if idx in self.vocab:
                text_bytes.extend(Span(self.vocab[idx]))
            elif idx in self.inverse_special_tokens:
                text_bytes.extend(self.inverse_special_tokens[idx].as_bytes())
            else:
                raise Error("invalid token id: ", idx)
        return String(from_utf8_lossy=Span(text_bytes))

    def encode_ordinary(mut self, text: String) raises -> List[Int]:
        """Encoding that ignores any special tokens."""
        # split text into chunks of text by categories defined in regex pattern
        var text_chunks = self.regex.findall(self.compiled_pattern, text)
        # all chunks of text are encoded separately, then results are joined
        var ids = List[Int]()
        for chunk in text_chunks:
            ids.extend(encode_bytes(byte_ids(String(chunk)), self.merges))
        return ids^

    def encode(mut self, text: String) raises -> List[Int]:
        """
        Unlike encode_ordinary, this function handles special tokens.
        ALLOWED_SPECIAL: can be "all"|"none"|"none_raise"
        if none_raise, then an error is raised if any special token is encountered in text
        this is the default tiktoken behavior right now as well
        any other behavior is either annoying, or a major footgun.
        """
        # decode the user desire w.r.t. handling of special tokens
        comptime assert (
            Self.ALLOWED_SPECIAL == "all"
            or Self.ALLOWED_SPECIAL == "none"
            or Self.ALLOWED_SPECIAL == "none_raise"
        ), "ALLOWED_SPECIAL must be one of 'all', 'none', 'none_raise'"

        comptime if Self.ALLOWED_SPECIAL == "none_raise":
            for token in self.special_tokens.keys():
                if token in text:
                    raise Error(
                        "text contains a special token but ALLOWED_SPECIAL is"
                        " 'none_raise'"
                    )
        if Self.ALLOWED_SPECIAL != "all" or len(self.special_tokens) == 0:
            # shortcut: if no special tokens, just use the ordinary encoding
            return self.encode_ordinary(text)

        # otherwise, we have to be careful with potential special tokens in text
        # we handle special tokens by splitting the text
        # based on the occurrence of any exact match with any of the special tokens
        # we can use re.split for this. note that surrounding the pattern with ()
        # makes it into a capturing group, so the special tokens will be included
        var special_pattern = String("(")
        for token in self.special_tokens.keys():
            if special_pattern != "(":
                special_pattern += "|"
            special_pattern += String(self.regex.escape(token))
        special_pattern += ")"
        var special_chunks = self.regex.split(special_pattern, text)

        # now all the special characters are separated from the rest of the text
        # all chunks of text are encoded separately, then results are joined
        var ids = List[Int]()
        for chunk in special_chunks:
            var part = String(chunk)
            if part in self.special_tokens:
                # this is a special token, encode it separately as a special case
                ids.append(self.special_tokens[part])
            else:
                # this is an ordinary sequence, encode it normally
                ids.extend(self.encode_ordinary(part))
        return ids^

    def save(self, file_prefix: String) raises -> None:
        """Write `file_prefix` + ".model", the file `load` reads back."""
        save_model(file_prefix, self.pattern, self.special_tokens, self.merges)

    def load(mut self, file_prefix: String) raises -> None:
        """Inverse of save(): reads `file_prefix` + ".model"."""
        load_model(file_prefix, self.pattern, self.special_tokens, self.merges)
        self.compiled_pattern = self.regex.compile(self.pattern)
        self.vocab = build_vocab(self.merges, self.special_tokens)
