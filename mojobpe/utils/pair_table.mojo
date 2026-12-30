comptime _EMPTY = -1


@fieldwise_init
struct PairEntry(ImplicitlyCopyable, Movable):
    var key: Int
    var value: Int


struct PairTable(Movable, Sized):
    """Hash table from a packed id pair (`IDPair.packed()`) to an `Int`.

    Counting pairs and looking up merge rules is nearly all the work in BPE,
    and a general purpose `Dict` is the bottleneck of both. This table does
    only what those two loops need: integer keys, no deletion, key and value
    side by side so that a hit costs a single memory access.

    Collisions move on to the next slot. At most one slot in eight is used,
    which makes them rare. Entries remember their insertion order, which is
    what resolves ties between equally frequent pairs.
    """

    var _entries: List[PairEntry]
    var _order: List[Int]  # used slots, in insertion order
    var _mask: Int
    var _shift: UInt64

    def __init__(out self, *, bits: Int = 10):
        """Create an empty table with `2**bits` slots."""
        self._entries = List[PairEntry](length=1 << bits, fill=PairEntry(_EMPTY, 0))
        self._order = List[Int]()
        self._mask = (1 << bits) - 1
        self._shift = UInt64(64 - bits)

    @always_inline("nodebug")
    def __len__(self) -> Int:
        return len(self._order)

    def clear(mut self):
        for slot in self._order:
            self._entries.unsafe_get(slot).key = _EMPTY
        self._order.clear()

    @always_inline("nodebug")
    def _find(self, key: Int) -> Int:
        """The slot holding `key`, or the empty slot where it belongs."""
        # Fibonacci hashing: the high bits of the product are well mixed.
        var slot = Int((UInt64(key) * 0x9E3779B97F4A7C15) >> self._shift)
        while True:
            var found = self._entries.unsafe_get(slot).key
            if found == key or found == _EMPTY:
                return slot
            slot = (slot + 1) & self._mask

    @always_inline("nodebug")
    def lookup(self, key: Int) -> PairEntry:
        """The entry of `key`; its own key differs if there is none.

        Cheaper than `get` in a hot loop, where merging the default value
        into the result costs more than comparing the key.
        """
        return self._entries.unsafe_get(self._find(key))

    @always_inline("nodebug")
    def get(self, key: Int, default: Int) -> Int:
        var entry = self.lookup(key)
        return entry.value if entry.key == key else default

    @always_inline("nodebug")
    def set(mut self, key: Int, value: Int):
        var slot = self._find(key)
        if self._entries.unsafe_get(slot).key == key:
            self._entries.unsafe_get(slot).value = value
        else:
            self._insert(slot, key, value)

    @always_inline("nodebug")
    def increment(mut self, key: Int):
        """Add one to the value of `key`, starting from 0 if it is new."""
        var slot = self._find(key)
        if self._entries.unsafe_get(slot).key == key:
            self._entries.unsafe_get(slot).value += 1
        else:
            self._insert(slot, key, 1)

    @always_inline("nodebug")
    def key_at(self, i: Int) -> Int:
        """The key of the `i`-th entry in insertion order."""
        return self._entries.unsafe_get(self._order[i]).key

    @always_inline("nodebug")
    def value_at(self, i: Int) -> Int:
        """The value of the `i`-th entry in insertion order."""
        return self._entries.unsafe_get(self._order[i]).value

    @no_inline
    def _insert(mut self, slot: Int, key: Int, value: Int):
        self._entries.unsafe_get(slot) = PairEntry(key, value)
        self._order.append(slot)
        if len(self._order) * 8 > len(self._entries):
            self._grow()

    def _grow(mut self):
        var bigger = Self(bits=65 - Int(self._shift))
        for i in range(len(self)):
            bigger.set(self.key_at(i), self.value_at(i))
        self = bigger^
