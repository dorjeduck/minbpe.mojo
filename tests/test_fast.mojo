"""The Fast tokenizers must give the same results as the faithful ones."""

from std.collections import Set
from std.testing import (
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
    TestSuite,
)

from mojobpe import (
    BasicTokenizer,
    FastBasicTokenizer,
    FastGPT4Tokenizer,
    FastRegexTokenizer,
    GPT4Tokenizer,
    RegexTokenizer,
)
from mojobpe.standards import (
    GPT2_SPLIT_PATTERN,
    GPT4_SPLIT_PATTERN,
    GPT4_SPECIAL_TOKENS,
)
from mojobpe.utils import (
    CHUNK_SEPARATOR,
    IDPair,
    MergeManager,
    MergeRule,
    PairCounts,
    PairTable,
)

comptime SPECIALS_STRING = """<|endoftext|>Hello world this is one document
<|endoftext|>And this is another document
<|endoftext|><|fim_prefix|>And this one has<|fim_suffix|> tokens.<|fim_middle|> FIM
<|endoftext|>Last document!!! 👋<|endofprompt|>"""


def corpus() raises -> String:
    return open("tests/taylorswift.txt", "r").read()


def texts() raises -> List[String]:
    return [
        "",
        "?",
        "hello world!!!? (안녕하세요!) lol123 😉",
        "  \n\n\t x  \r\n",
        SPECIALS_STRING,
        corpus(),
    ]


def read(path: String) raises -> String:
    return open(path, "r").read()


def test_basic() raises:
    var simple = BasicTokenizer()
    var fast = FastBasicTokenizer()
    simple.train(corpus(), 512)
    fast.train(corpus(), 512)
    simple.save("tests/tmp_simple")
    fast.save("tests/tmp_fast")
    assert_equal(read("tests/tmp_fast.model"), read("tests/tmp_simple.model"))

    var loaded = FastBasicTokenizer()
    loaded.load("tests/tmp_simple")
    for text in texts():
        var ids = simple.encode(text)
        assert_equal(fast.encode(text), ids)
        assert_equal(loaded.encode(text), ids)
        assert_equal(fast.decode(ids), text)
        assert_equal(loaded.decode(ids), text)


def test_regex() raises:
    var simple = RegexTokenizer[GPT4_SPLIT_PATTERN]()
    var fast = FastRegexTokenizer[GPT4_SPLIT_PATTERN]()
    for pattern in [String(GPT4_SPLIT_PATTERN), String(GPT2_SPLIT_PATTERN)]:
        simple.clear()
        fast.clear()
        simple.set_pattern(pattern)
        fast.set_pattern(pattern)
        simple.register_special_tokens(GPT4_SPECIAL_TOKENS)
        fast.register_special_tokens(GPT4_SPECIAL_TOKENS)
        simple.train(corpus(), 512, False)
        fast.train(corpus(), 512, False)
        simple.save("tests/tmp_simple")
        fast.save("tests/tmp_fast")
        assert_equal(
            read("tests/tmp_fast.model"), read("tests/tmp_simple.model")
        )

        var loaded = FastRegexTokenizer[GPT4_SPLIT_PATTERN]()
        loaded.load("tests/tmp_simple")
        assert_equal(loaded.get_split_pattern(), pattern)
        for text in texts():
            var ids = simple.encode(text)
            assert_equal(fast.encode(text), ids)
            assert_equal(loaded.encode(text), ids)
            assert_equal(fast.encode_ordinary(text), simple.encode_ordinary(text))
            assert_equal(fast.decode(ids), text)
            assert_equal(loaded.decode(ids), text)


def test_gpt4() raises:
    var simple = GPT4Tokenizer()
    var fast = FastGPT4Tokenizer()
    var fast_none = FastGPT4Tokenizer["none"]()
    for text in texts():
        var ids = simple.encode(text)
        assert_equal(fast.encode(text), ids)
        assert_equal(fast.decode(ids), text)
        assert_equal(fast_none.encode(text), simple.encode_ordinary(text))


def test_gpt4_is_pretrained_only() raises:
    var tokenizer = FastGPT4Tokenizer()
    with assert_raises(contains="cannot be trained"):
        tokenizer.train("hello world", 260)
    with assert_raises(contains="cannot be saved"):
        tokenizer.save("tests/tmp_gpt4")
    with assert_raises(contains="cannot be loaded"):
        tokenizer.load("tests/tmp_gpt4")


def test_vocab_size_too_large() raises:
    var basic = FastBasicTokenizer()
    with assert_raises(contains="vocab size too large"):
        basic.train("abab", 256 + 8)
    var regex = FastRegexTokenizer[GPT4_SPLIT_PATTERN]()
    with assert_raises(contains="vocab size too large"):
        regex.train("abab", 256 + 8, False)


def test_none_raise_rejects_special_token() raises:
    var tokenizer = FastRegexTokenizer[GPT4_SPLIT_PATTERN, "none_raise"]()
    tokenizer.register_special_tokens(GPT4_SPECIAL_TOKENS)
    tokenizer.train("hello world hello world", 260, False)

    assert_equal(tokenizer.decode(tokenizer.encode("hello")), "hello")
    with assert_raises(contains="none_raise"):
        _ = tokenizer.encode("hello<|endoftext|>world")


def test_merge_manager_unique_pairs() raises:
    # "abab" -> pairs (a,b) (b,a) (a,b); the repeat must be reported once,
    # in first-occurrence order.
    var ids: List[Int] = [97, 98, 97, 98]
    var pairs = MergeManager.get_unique_pairs(ids)
    assert_equal(len(pairs), 2)
    assert_true(pairs[0] == IDPair(97, 98))
    assert_true(pairs[1] == IDPair(98, 97))


def test_merge_manager_merge() raises:
    var ids: List[Int] = [97, 98, 99, 97, 98]
    var expected: List[Int] = [256, 99, 256]
    MergeManager.merge(ids, MergeRule(IDPair(97, 98), 256))
    assert_equal(ids, expected)


def test_merge_manager_stats() raises:
    var stats = PairCounts()
    var ids: List[UInt32] = [97, 98, 97, 98]
    MergeManager.update_stats(stats, ids)

    assert_equal(len(stats), 2)
    assert_equal(stats.count(IDPair(97, 98)), 2)
    assert_equal(stats.count(IDPair(98, 97)), 1)
    assert_equal(stats.count(IDPair(1, 2)), 0)
    assert_true(stats.max_pair(ids, 0) == IDPair(97, 98))


def test_max_pair_tie() raises:
    """A tie goes to the pair that is first in the text, not in the table."""
    var stats = PairCounts()
    var ids: List[UInt32] = [1, 2, 3, 4]
    MergeManager.update_stats(stats, [3, 4, 9, 2, 3, 9, 1, 2])
    assert_equal(stats.count(IDPair(9, 1)), 1)
    assert_true(stats.max_pair(ids, 0) == IDPair(1, 2))


def to_uint32(ids: List[Int]) -> List[UInt32]:
    var res = List[UInt32]()
    for id in ids:
        res.append(UInt32(id))
    return res^


def test_merge_and_update() raises:
    """The corrected counts must be those of counting all pairs again."""
    var sep = CHUNK_SEPARATOR
    var texts: List[List[Int]] = [
        [1, 2, 1, 2, 3, 1, 2],
        [1, 1, 1, 1, 1, 2, 1, 1],
        [3, 1, 1, 2, 1, 2, 2, 1, 2, 3],
        [1, 2, sep, 1, 2, 2, sep, 2, sep, 1, 2, sep],
        [1, 2],
    ]
    for text in texts:
        for rule in [MergeRule(1, 2, 300), MergeRule(1, 1, 301)]:
            var merged = text.copy()
            MergeManager.merge(merged, rule)
            var counted = PairCounts()
            MergeManager.update_stats(counted, to_uint32(merged))

            var ids = to_uint32(text)
            var stats = PairCounts()
            MergeManager.update_stats(stats, ids)
            MergeManager.merge_and_update(ids, rule, stats)
            assert_equal(ids, to_uint32(merged))
            for a in [1, 2, 3, 300, 301, sep]:
                for b in [1, 2, 3, 300, 301, sep]:
                    assert_equal(
                        stats.count(IDPair(a, b)), counted.count(IDPair(a, b))
                    )


def test_pair_counts_skip_separator() raises:
    """A pair must not reach across a chunk boundary, however frequent."""
    var stats = PairCounts()
    var sep = UInt32(CHUNK_SEPARATOR)
    var ids: List[UInt32] = [97, sep, 97, sep, 97, 98, sep, sep]
    MergeManager.update_stats(stats, ids)
    assert_true(stats.max_pair(ids, 0) == IDPair(97, 98))

    stats = PairCounts()
    var single_id_chunks: List[UInt32] = [97, sep, 97, sep]
    MergeManager.update_stats(stats, single_id_chunks)
    with assert_raises(contains="vocab size too large"):
        _ = stats.max_pair(single_id_chunks, 0)


def test_pair_table() raises:
    """Entries and their insertion order must survive growth and `clear`."""
    var table = PairTable()
    for round in range(2):
        for i in range(5000):
            table.set(IDPair(i % 71, i).packed(), i + round)
        assert_equal(len(table), 5000)
        for i in range(5000):
            assert_equal(table.key_at(i), IDPair(i % 71, i).packed())
            assert_equal(table.value_at(i), i + round)
            assert_equal(table.get(IDPair(i % 71, i).packed(), -1), i + round)
        assert_equal(table.get(IDPair(71, 0).packed(), -1), -1)

        table.set(IDPair(0, 0).packed(), 41)
        table.increment(IDPair(0, 0).packed())
        table.increment(IDPair(71, 0).packed())
        assert_equal(table.get(IDPair(0, 0).packed(), -1), 42)
        assert_equal(table.get(IDPair(71, 0).packed(), -1), 1)

        table.clear()
        assert_equal(len(table), 0)
        assert_equal(table.get(IDPair(0, 0).packed(), -1), -1)


def test_apply_rules_large_merge_id() raises:
    """Merge ids of 100000 and above, as GPT-4 has them, must be applied."""
    var merge_manager = MergeManager()
    merge_manager.add_rule(MergeRule(97, 98, 100255))
    var ids: List[Int] = [97, 98, 99]
    var expected: List[Int] = [100255, 99]
    merge_manager.apply_rules(ids)
    assert_equal(ids, expected)


def test_idpair_as_key() raises:
    """IDPair relies on reflection-derived __eq__/__hash__ to key the stdlib
    containers that replaced the vendored compact-dict."""
    var a = IDPair(1, 2)
    var b = IDPair(1, 2)
    var c = IDPair(2, 1)

    assert_true(a == b)
    assert_true(a != c)
    assert_equal(hash(a), hash(b))

    var d = Dict[IDPair, Int]()
    d[a] = 7
    assert_equal(d.get(b, -1), 7)
    assert_equal(d.get(c, -1), -1)

    var s = Set[IDPair]()
    assert_false(Bool(s.insert(a)))
    assert_true(Bool(s.insert(b)))
    assert_true(c not in s)


def test_idpair_model_string() raises:
    assert_equal(IDPair(12, 34).get_model_string(), "12 34")
    assert_equal(String(IDPair(12, 34)), "(12, 34)")
    assert_equal(String(MergeRule(IDPair(12, 34), 256)), "(12, 34) -> 256")


def test_idpair_packed_roundtrip() raises:
    """`packed` is the dictionary key on the hot paths; it must be lossless."""
    for a in [0, 1, 255, 256, 511, 100257, 4294967295]:
        for b in [0, 1, 255, 256, 511, 100257, 4294967295]:
            var p = IDPair(a, b)
            assert_equal(IDPair.from_packed(p.packed()), p)

    assert_true(IDPair(1, 2).packed() != IDPair(2, 1).packed())


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
