from std.python import Python
from std.testing import assert_equal, assert_raises, assert_true, TestSuite

from mojobpe import BasicTokenizer, GPT4Tokenizer, RegexTokenizer
from mojobpe.standards import (
    GPT2_SPLIT_PATTERN,
    GPT4_SPLIT_PATTERN,
    GPT4_SPECIAL_TOKENS,
)
from mojobpe.base import get_stats, merge, most_frequent

comptime TAYLORSWIFT = "tests/taylorswift.txt"


def corpus() raises -> String:
    return open(TAYLORSWIFT, "r").read()


def test_get_stats() raises:
    var stats = Dict[Tuple[Int, Int], Int]()
    get_stats([1, 2, 3, 1, 2], stats)
    assert_equal(len(stats), 3)
    assert_equal(stats[(1, 2)], 2)
    assert_equal(stats[(2, 3)], 1)
    assert_equal(stats[(3, 1)], 1)
    # a second list adds to the counts, but forms no pair with the first
    get_stats([3, 1], stats)
    assert_equal(len(stats), 3)
    assert_equal(stats[(3, 1)], 2)
    # ties go to the first occurrence
    assert_true(most_frequent(stats) == (1, 2))


def test_merge() raises:
    var expected: List[Int] = [4, 3, 4]
    assert_equal(merge([1, 2, 3, 1, 2], (1, 2), 4), expected)
    var overlapping: List[Int] = [4, 1, 2]
    assert_equal(merge([1, 1, 1, 2], (1, 1), 4), overlapping)


def test_quickstart() raises:
    """The documented quickstart example must reproduce minbpe's output."""
    var text = "aaabdaaabac"
    var tokenizer = BasicTokenizer()
    tokenizer.train(text, 256 + 3)

    var expected: List[Int] = [258, 100, 258, 97, 99]
    assert_equal(tokenizer.encode(text), expected)
    assert_equal(tokenizer.decode(expected), text)


def test_basic_roundtrip() raises:
    var text = corpus()
    var tokenizer = BasicTokenizer()
    tokenizer.train(text, 512)

    var encoded = tokenizer.encode(text)
    assert_true(len(encoded) < text.byte_length())
    assert_equal(tokenizer.decode(encoded), text)


def test_regex_roundtrip() raises:
    var text = corpus()
    var tokenizer = RegexTokenizer[GPT4_SPLIT_PATTERN]()
    tokenizer.train(text, 512, False)

    var encoded = tokenizer.encode(text)
    assert_true(len(encoded) < text.byte_length())
    assert_equal(tokenizer.decode(encoded), text)


def test_training_matches_minbpe() raises:
    """The files in models/ hold the merges the Python original learns."""
    var basic = BasicTokenizer()
    basic.train(corpus(), 512)
    basic.save("tests/tmp_basic")
    assert_equal(
        open("tests/tmp_basic.model", "r").read(),
        open("models/basic.model", "r").read(),
    )

    var regex = RegexTokenizer[GPT4_SPLIT_PATTERN]()
    regex.register_special_tokens(GPT4_SPECIAL_TOKENS)
    regex.train(corpus(), 512)
    regex.save("tests/tmp_regex")
    assert_equal(
        open("tests/tmp_regex.model", "r").read(),
        open("models/regex.model", "r").read(),
    )


def test_unknown_id() raises:
    var basic = BasicTokenizer()
    with assert_raises(contains="invalid token id: 256"):
        _ = basic.decode([97, 256])
    var regex = RegexTokenizer[GPT4_SPLIT_PATTERN]()
    with assert_raises(contains="invalid token id: 256"):
        _ = regex.decode([97, 256])


def test_basic_save_load() raises:
    var text = "aaabdaaabac"
    var tokenizer = BasicTokenizer()
    tokenizer.train(text, 256 + 3)
    var expected = tokenizer.encode(text)

    tokenizer.save("tests/tmp_basic")

    var loaded = BasicTokenizer()
    loaded.load("tests/tmp_basic")
    assert_equal(loaded.encode(text), expected)
    # `load` must replay the merges into the vocab, or the loaded tokenizer
    # encodes correctly but decodes to a truncated string.
    assert_equal(loaded.decode(loaded.encode(text)), text)


def test_regex_save_load() raises:
    var text = corpus()
    var tokenizer = RegexTokenizer[GPT4_SPLIT_PATTERN]()
    tokenizer.register_special_tokens(GPT4_SPECIAL_TOKENS)
    tokenizer.train(text, 300, False)
    var expected = tokenizer.encode(text)

    tokenizer.save("tests/tmp_regex")

    var loaded = RegexTokenizer[GPT4_SPLIT_PATTERN]()
    loaded.load("tests/tmp_regex")
    assert_equal(loaded.encode(text), expected)
    assert_equal(loaded.decode(loaded.encode(text)), text)


def test_special_tokens() raises:
    var tokenizer = RegexTokenizer[GPT4_SPLIT_PATTERN]()
    tokenizer.register_special_tokens(GPT4_SPECIAL_TOKENS)
    tokenizer.train("hello world hello", 260, False)

    var encoded = tokenizer.encode("hello<|endoftext|>world")
    assert_true(100257 in encoded)
    assert_equal(tokenizer.decode(encoded), "hello<|endoftext|>world")


def test_utf8_roundtrip() raises:
    """Multi-byte codepoints must survive encode/decode.

    The vocab stores raw bytes, so a token may hold a partial UTF-8 sequence;
    `decode` therefore concatenates bytes and decodes once at the end.
    """
    var unit = "caf\u00e9 na\u00efve \u2014 \U0001f525 \u4f60\u597d "
    var text = String(capacity_bytes=unit.byte_length() * 40)
    for _ in range(40):
        text += unit
    var tokenizer = BasicTokenizer()
    tokenizer.train(text, 276)

    var decoded = tokenizer.decode(tokenizer.encode(text))
    assert_equal(decoded, text)
    assert_equal(decoded.byte_length(), text.byte_length())


def test_utf8_roundtrip_full_corpus() raises:
    """The corpus contains non-ASCII punctuation; it must round-trip exactly."""
    var text = corpus()
    var tokenizer = BasicTokenizer()
    tokenizer.train(text, 512)

    var decoded = tokenizer.decode(tokenizer.encode(text))
    assert_equal(decoded.byte_length(), text.byte_length())
    assert_equal(decoded, text)


def test_vocab_size_too_large() raises:
    """Asking for more merges than the text supports must raise, not crash.

    "abab" collapses to a single token after 3 merges, so a 4th has no pair
    left to work on.
    """
    var tokenizer = BasicTokenizer()
    with assert_raises(contains="vocab size too large"):
        tokenizer.train("abab", 256 + 8)


def test_vocab_size_too_large_regex() raises:
    var tokenizer = RegexTokenizer[GPT4_SPLIT_PATTERN]()
    with assert_raises(contains="vocab size too large"):
        tokenizer.train("abab", 256 + 8, False)


def test_clear_keeps_pattern() raises:
    """`clear` drops learned state; the split pattern is configuration."""
    var tokenizer = RegexTokenizer[GPT4_SPLIT_PATTERN]()
    tokenizer.train("hello world hello world", 260, False)
    tokenizer.clear()

    assert_equal(tokenizer.get_split_pattern(), GPT4_SPLIT_PATTERN)
    # Must still be usable after clearing.
    tokenizer.train("hello world hello world", 260, False)
    assert_equal(tokenizer.decode(tokenizer.encode("hello")), "hello")


def test_set_pattern() raises:
    var tokenizer = RegexTokenizer[GPT4_SPLIT_PATTERN]()
    tokenizer.set_pattern(GPT2_SPLIT_PATTERN)

    assert_equal(tokenizer.get_split_pattern(), GPT2_SPLIT_PATTERN)
    tokenizer.train("hello world hello world", 260, False)
    assert_equal(tokenizer.decode(tokenizer.encode("hello")), "hello")


def test_save_keeps_set_pattern() raises:
    """`save` must write the pattern in use, not the compile-time default."""
    var tokenizer = RegexTokenizer[GPT4_SPLIT_PATTERN]()
    tokenizer.set_pattern(GPT2_SPLIT_PATTERN)
    tokenizer.train("hello world hello world", 260, False)
    tokenizer.save("tests/tmp_set_pattern")

    var loaded = RegexTokenizer[GPT4_SPLIT_PATTERN]()
    loaded.load("tests/tmp_set_pattern")
    assert_equal(loaded.get_split_pattern(), GPT2_SPLIT_PATTERN)


def test_none_raise_rejects_special_token() raises:
    var tokenizer = RegexTokenizer[GPT4_SPLIT_PATTERN, "none_raise"]()
    tokenizer.register_special_tokens(GPT4_SPECIAL_TOKENS)
    tokenizer.train("hello world hello world", 260, False)

    assert_equal(tokenizer.decode(tokenizer.encode("hello")), "hello")
    with assert_raises(contains="none_raise"):
        _ = tokenizer.encode("hello<|endoftext|>world")


comptime SPECIALS_STRING = """<|endoftext|>Hello world this is one document
<|endoftext|>And this is another document
<|endoftext|><|fim_prefix|>And this one has<|fim_suffix|> tokens.<|fim_middle|> FIM
<|endoftext|>Last document!!! 👋<|endofprompt|>"""


def tiktoken_encode(text: String, allowed_special: String) raises -> List[Int]:
    var enc = Python.import_module("tiktoken").get_encoding("cl100k_base")
    var ids = List[Int]()
    if allowed_special == "none":
        for id in enc.encode_ordinary(text):
            ids.append(Int(py=id))
    else:
        for id in enc.encode(text, allowed_special=allowed_special):
            ids.append(Int(py=id))
    return ids^


def test_gpt4_tiktoken_equality() raises:
    """GPT4Tokenizer must match the official GPT-4 tokenizer."""
    var tokenizer = GPT4Tokenizer()
    var texts: List[String] = [
        "",
        "?",
        "hello world!!!? (안녕하세요!) lol123 😉",
        SPECIALS_STRING,
        corpus(),
    ]
    for text in texts:
        var ids = tokenizer.encode(text)
        assert_equal(ids, tiktoken_encode(text, "all"))
        assert_equal(tokenizer.decode(ids), text)


def test_gpt4_ignores_special_tokens() raises:
    var tokenizer = GPT4Tokenizer["none"]()
    var ids = tokenizer.encode(SPECIALS_STRING)
    assert_equal(ids, tiktoken_encode(SPECIALS_STRING, "none"))
    assert_equal(tokenizer.decode(ids), SPECIALS_STRING)


def test_gpt4_is_pretrained_only() raises:
    var tokenizer = GPT4Tokenizer()
    with assert_raises(contains="cannot be trained"):
        tokenizer.train("hello world", 260)
    with assert_raises(contains="cannot be saved"):
        tokenizer.save("tests/tmp_gpt4")
    with assert_raises(contains="cannot be loaded"):
        tokenizer.load("tests/tmp_gpt4")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
