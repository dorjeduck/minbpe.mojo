"""What BasicTokenizer and RegexTokenizer have in common, after minbpe's base.py.

Mojo has no class inheritance, so the methods of minbpe's base class are
functions here.
"""


def byte_ids(text: String) -> List[Int]:
    """The UTF-8 bytes of `text` as integers in range 0..255."""
    var ids = List[Int]()
    for byte in text.as_bytes():
        ids.append(Int(byte))
    return ids^


def get_stats(ids: List[Int], mut counts: Dict[Tuple[Int, Int], Int]) raises:
    """Add the counts of consecutive pairs in `ids` to `counts`.

    Example: [1, 2, 3, 1, 2] -> {(1, 2): 2, (2, 3): 1, (3, 1): 1}
    """
    for i in range(len(ids) - 1):  # iterate consecutive elements
        var pair = (ids[i], ids[i + 1])
        counts[pair] = counts.get(pair, 0) + 1


def most_frequent(stats: Dict[Tuple[Int, Int], Int]) raises -> Tuple[Int, Int]:
    """The pair with the highest count, the first one counted if there are more.
    """
    var best = (0, 0)
    var best_count = 0
    for item in stats.items():
        if item.value > best_count:
            best = item.key
            best_count = item.value
    if best_count == 0:
        raise Error("vocab size too large: no pair is left to merge")
    return best


def merge(ids: List[Int], pair: Tuple[Int, Int], idx: Int) -> List[Int]:
    """Replace all consecutive occurrences of `pair` in `ids` with `idx`.

    Example: ids=[1, 2, 3, 1, 2], pair=(1, 2), idx=4 -> [4, 3, 4]
    """
    var newids = List[Int](capacity=len(ids))
    var i = 0
    while i < len(ids):
        # if not at the very last position AND the pair matches, replace it
        if (
            ids[i] == pair[0]
            and i < len(ids) - 1
            and ids[i + 1] == pair[1]
        ):
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids^


def encode_bytes(
    var ids: List[Int], merges: Dict[Tuple[Int, Int], Int]
) raises -> List[Int]:
    """Apply `merges` to the bytes `ids`, the earliest learned first."""
    while len(ids) >= 2:
        # find the pair with the lowest merge index
        var stats = Dict[Tuple[Int, Int], Int]()
        get_stats(ids, stats)
        var pair = (0, 0)
        var idx = Int.max
        for candidate in stats.keys():
            var candidate_idx = merges.get(candidate, Int.max)
            if candidate_idx < idx:
                pair = candidate
                idx = candidate_idx
        if idx == Int.max:
            break  # nothing else can be merged anymore
        # otherwise let's merge the best pair (lowest merge index)
        ids = merge(ids, pair, idx)
    return ids^


def print_merge(
    round: Int,
    num_merges: Int,
    pair: Tuple[Int, Int],
    idx: Int,
    token: List[UInt8],
    count: Int,
):
    print(
        "merge ", round, "/", num_merges, ": (", pair[0], ", ", pair[1], ") -> ",
        idx, " (b'", String(from_utf8_lossy=Span(token)), "') had ", count,
        " occurrences", sep="",
    )


def build_vocab(
    merges: Dict[Tuple[Int, Int], Int], special_tokens: Dict[String, Int]
) raises -> Dict[Int, List[UInt8]]:
    """The bytes of every token, which follow from the merges."""
    var vocab = Dict[Int, List[UInt8]]()
    for idx in range(256):
        vocab[idx] = [UInt8(idx)]
    for item in merges.items():
        vocab[item.value] = vocab[item.key[0]] + vocab[item.key[1]].copy()
    for item in special_tokens.items():
        vocab[item.value] = List[UInt8](Span(item.key.as_bytes()))
    return vocab^


def save_model(
    file_prefix: String,
    pattern: String,
    special_tokens: Dict[String, Int],
    merges: Dict[Tuple[Int, Int], Int],
) raises:
    """Write `file_prefix` + ".model", the file `load_model` reads back."""
    with open(file_prefix + ".model", "w") as f:
        # write the version, pattern and merges, that's all that's needed
        f.write("minbpe v1\n")
        f.write(pattern, "\n")
        # write the special tokens, first the number of them, then each one
        f.write(len(special_tokens), "\n")
        for item in special_tokens.items():
            f.write(item.key, " ", item.value, "\n")
        # the merges dict
        for pair in merges.keys():
            f.write(pair[0], " ", pair[1], "\n")


def load_model(
    file_prefix: String,
    mut pattern: String,
    mut special_tokens: Dict[String, Int],
    mut merges: Dict[Tuple[Int, Int], Int],
) raises:
    """Inverse of `save_model`."""
    with open(file_prefix + ".model", "r") as f:
        var lines = f.read().split("\n")
        # read the version
        if lines[0].strip() != "minbpe v1":
            raise Error("wrong model version: ", lines[0].strip())
        # read the pattern
        pattern = String(lines[1].strip())
        # read the special tokens
        special_tokens.clear()
        var num_special = Int(lines[2].strip())
        for i in range(3, 3 + num_special):
            var parts = lines[i].strip().split(" ")
            special_tokens[String(parts[0])] = Int(parts[1])
        # read the merges
        merges.clear()
        var idx = 256
        for i in range(3 + num_special, len(lines)):
            var line = lines[i].strip()
            if line.byte_length() == 0:
                continue  # the end of the file
            var parts = line.split(" ")
            merges[(Int(parts[0]), Int(parts[1]))] = idx
            idx += 1
