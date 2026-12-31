from std.collections import Set
from std.hash import Hasher

from .pair_table import PairTable
from .tat import print_list_int, distribute_jobs

# Stands between the text chunks when RegexTokenizer trains on one id list.
# Pairs containing it are counted like any other, which is cheaper than testing
# for them in the counting loop, but `PairCounts.max_pair` never returns one.
# (2^32 - 1 is not available: paired with itself it is PairTable's empty key.)
comptime CHUNK_SEPARATOR = 0xFFFFFFFE


@fieldwise_init
struct IDPair(Equatable, Hashable, ImplicitlyCopyable, Movable, Writable):
    var data: SIMD[DType.uint64, 2]

    @always_inline("nodebug")
    def __init__(out self):
        self.data = SIMD[DType.uint64, 2](-1, -1)

    @always_inline("nodebug")
    def __init__(out self, id1: Int, id2: Int):
        self.data = SIMD[DType.uint64, 2](UInt64(id1), UInt64(id2))

    @always_inline("nodebug")
    def __init__(out self, id1: String, id2: String) raises:
        self.data = SIMD[DType.uint64, 2](UInt64(atol(id1)), UInt64(atol(id2)))

    @always_inline("nodebug")
    def packed(self) -> Int:
        """The pair as a single word, for use as a dictionary key.

        Both ids are below 2^32, so they pack into one Int. Hashing that is
        markedly cheaper than hashing the 16-byte SIMD, and the containers on
        the hot paths key on it rather than on `IDPair`.
        """
        return Int((self.data[0] << 32) | self.data[1])

    @staticmethod
    @always_inline("nodebug")
    def from_packed(key: Int) -> Self:
        var k = UInt64(key)
        return Self(Int(k >> 32), Int(k & 0xFFFFFFFF))

    @always_inline("nodebug")
    def __contains__(self, id: Int) -> Bool:
        return self.data[0] == UInt64(id) or self.data[1] == UInt64(id)

    @always_inline("nodebug")
    def __hash__[H: Hasher](self, mut hasher: H):
        # The reflection default would hash all 16 bytes of `data`.
        ((self.data[0] << 32) | self.data[1]).__hash__(hasher)

    @always_inline("nodebug")
    def write_to(self, mut writer: Some[Writer]):
        writer.write("(", self.data[0], ", ", self.data[1], ")")

    @always_inline("nodebug")
    def get_model_string(self) -> String:
        return String(self.data[0]) + " " + String(self.data[1])

    @always_inline("nodebug")
    def as_chr(self) -> String:
        return chr(Int(self.data[0])) + chr(Int(self.data[1]))


struct MergeRule(ImplicitlyCopyable, Movable, Writable):
    var input_id_pair: IDPair
    var merge_id: Int

    @always_inline("nodebug")
    def __init__(out self, input_id_pair: IDPair, merge_id: Int):
        self.input_id_pair = input_id_pair
        self.merge_id = merge_id

    @always_inline("nodebug")
    def __init__(out self, input_id1: Int, input_id2: Int, merge_id: Int):
        self.input_id_pair = IDPair(input_id1, input_id2)
        self.merge_id = merge_id

    @always_inline("nodebug")
    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.input_id_pair, " -> ", self.merge_id)


struct PairCounts(Movable, Sized):
    """Counts of adjacent id pairs.

    Pairs are keyed by `IDPair.packed()`; see `PairTable` for why this is not
    a `Dict` or `Counter`.
    """

    var _table: PairTable

    def __init__(out self):
        self._table = PairTable()

    @always_inline("nodebug")
    def __len__(self) -> Int:
        return len(self._table)

    @always_inline("nodebug")
    def add(mut self, key: Int, count: Int = 1):
        """Count `count` occurrences of the pair packed into `key`."""
        self._table.increment(key, count)

    @always_inline("nodebug")
    def count(self, pair: IDPair) -> Int:
        """How often `pair` was seen, 0 if never."""
        return self._table.get(pair.packed(), 0)

    def max_pair(self, ids: List[UInt32], merges_done: Int) raises -> IDPair:
        """The most frequent pair, ties going to the one that is first in `ids`.

        Args:
            ids: The ids whose pairs were counted.
            merges_done: Merges completed so far, used for the error message.

        Raises:
            If no pairs were counted, i.e. the text is already fully merged
            and the requested vocab size cannot be reached.
        """
        var best = IDPair()
        var best_count = 0
        var tied = False
        for i in range(len(self)):
            var count = self._table.value_at(i)
            if count > 0 and count >= best_count:
                var pair = IDPair.from_packed(self._table.key_at(i))
                if CHUNK_SEPARATOR not in pair:
                    tied = count == best_count
                    best = pair
                    best_count = count

        if best_count == 0:
            raise Error(
                "vocab size too large: the text is fully merged after ",
                merges_done,
                " merges, so no pair is left to merge (the largest usable",
                " vocab size for this text is ",
                256 + merges_done,
                ")",
            )

        if tied:
            for i in range(len(ids) - 1):
                var pair = IDPair(
                    Int(ids.unsafe_get(i)), Int(ids.unsafe_get(i + 1))
                )
                if self.count(pair) == best_count and CHUNK_SEPARATOR not in pair:
                    return pair
        return best


struct MergeManager:
    var merge_rules: List[MergeRule]
    var merge_table: PairTable

    @always_inline("nodebug")
    def __init__(out self):
        self.merge_rules = List[MergeRule]()
        self.merge_table = PairTable()

    @always_inline("nodebug")
    def clear(mut self):
        self.merge_rules.clear()
        self.merge_table.clear()

    @always_inline("nodebug")
    def add_rule(mut self, merge_rule: MergeRule):
        self.merge_rules.append(merge_rule)
        self.merge_table.set(
            merge_rule.input_id_pair.packed(), merge_rule.merge_id
        )

    @always_inline("nodebug")
    def apply_rules(self, mut ids: List[Int]) -> None:
        while True:
            var min_val = Int.max
            var min_key = 0

            # No need to deduplicate the pairs first: merge ids are unique, so
            # repeated pairs simply re-find the same rank.
            for i in range(len(ids) - 1):
                var key = (ids.unsafe_get(i) << 32) | ids.unsafe_get(i + 1)
                var rule = self.merge_table.lookup(key)
                if rule.key == key and rule.value < min_val:
                    min_val = rule.value
                    min_key = key

            if min_val < Int.max:
                MergeManager.merge(
                    ids, MergeRule(IDPair.from_packed(min_key), min_val)
                )
            else:
                break

    @always_inline("nodebug")
    def apply_rules_slow(mut self, mut ids: List[Int]) raises -> None:
        while True:
            var merged = False
            var unique_pairs = MergeManager.get_unique_pairs(ids)
            for rule in self.merge_rules:
                for up in unique_pairs:
                    if rule.input_id_pair == up:
                        MergeManager.merge(ids, rule)
                        merged = True
                        break
                if merged:
                    break
            if not merged:
                break

    @staticmethod
    def get_unique_pairs(ids: List[Int]) raises -> List[IDPair]:
        var tmp = Set[Int]()

        var unique_pairs = List[IDPair]()

        for i in range(0, len(ids) - 1):
            var key = (ids[i] << 32) | ids[i + 1]
            if not tmp.insert(key):
                unique_pairs.append(IDPair.from_packed(key))

        return unique_pairs^

    @staticmethod
    @always_inline("nodebug")
    def update_stats(mut stats: PairCounts, ids: List[UInt32]) -> None:
        for i in range(0, len(ids) - 1):
            stats.add(
                (Int(ids.unsafe_get(i)) << 32) | Int(ids.unsafe_get(i + 1))
            )

    @staticmethod
    @always_inline("nodebug")
    def merge(mut ids: List[Int], merge_rule: MergeRule) -> None:
        var id1 = Int(merge_rule.input_id_pair.data[0])
        var id2 = Int(merge_rule.input_id_pair.data[1])
        var n = len(ids)
        var i = 0
        var end = 0  # the merged ids are written back to ids[:end]
        while i < n:
            var id = ids.unsafe_get(i)
            if id == id1 and i < n - 1 and ids.unsafe_get(i + 1) == id2:
                id = merge_rule.merge_id
                i += 1
            ids.unsafe_get(end) = id
            i += 1
            end += 1
        ids.shrink(end)

    @staticmethod
    def merge_and_update(
        mut ids: List[UInt32], merge_rule: MergeRule, mut stats: PairCounts
    ) -> None:
        """`merge` that also corrects `stats`, the counts of the pairs in `ids`.

        Only the pairs next to a merged spot change: when `a b` becomes `n` in
        `x a b y`, the pairs `x a`, `a b` and `b y` go, `x n` and `n y` come.
        This is much cheaper than counting all pairs again.
        """
        var pair = merge_rule.input_id_pair
        var id1 = UInt32(pair.data[0])
        var id2 = UInt32(pair.data[1])
        var new_id = UInt32(merge_rule.merge_id)
        var n = len(ids)
        var i = 0
        var end = 0  # the merged ids are written back to ids[:end]
        var after_merge = False  # whether the last id written is a new one
        while i < n:
            var id = ids.unsafe_get(i)
            if id == id1 and i < n - 1 and ids.unsafe_get(i + 1) == id2:
                if end > 0:
                    var left = ids.unsafe_get(end - 1)
                    # right after a merge, `x a` was its `b y` and is gone already
                    if not after_merge:
                        stats.add((Int(left) << 32) | Int(id1), -1)
                    stats.add((Int(left) << 32) | Int(new_id))
                if i + 2 < n:
                    stats.add(
                        (Int(id2) << 32) | Int(ids.unsafe_get(i + 2)), -1
                    )
                id = new_id
                i += 2
                after_merge = True
            else:
                if after_merge:
                    stats.add((Int(new_id) << 32) | Int(id))
                i += 1
                after_merge = False
            ids.unsafe_get(end) = id
            end += 1
        ids.shrink(end)
        # every `a b` was merged
        stats.add(pair.packed(), -stats.count(pair))

    @staticmethod
    def print_merge_round(
        round: Int,
        total: Int,
        merge_rule: MergeRule,
        new_vocab: String,
        occurrences: Int,
    ) -> None:
        print(
            "merge "
            + String(round)
            + "/"
            + String(total)
            + ": "
            + String(merge_rule)
            + " (b'"
            + new_vocab
            + "') had "
            + String(occurrences)
            + " occurrences"
        )
