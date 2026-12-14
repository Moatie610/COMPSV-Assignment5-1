"""Timed Challenge Performance Lab (`performance_lab.py`).

Contains five algorithm/data-structure solutions, edge-case tests, required
complexity analyses after each problem, and an optimized refactoring on Problem 2.
"""


# =====================================================================
# Challenge 1: Two Sum (Index Lookup for Target Pair)
# Given a list of integers `nums` and an integer `target`, return `(i, j)`
# such that `nums[i] + nums[j] == target` and `i < j`, or `None` if no
# valid pair exists.
# =====================================================================
def two_sum(nums, target):
    """Return indices `(i, j)` of two elements summing to `target`, else None."""
    seen = {}
    for idx, val in enumerate(nums):
        complement = target - val
        if complement in seen:
            return (seen[complement], idx)
        seen[val] = idx
    return None


"""
Complexity Analysis — Problem 1 (`two_sum`):
- Best, Worst, and Average-Case Time Complexity:
  * Best case: O(1) if the first two elements form the target sum (e.g.,
    index 0 and index 1).
  * Worst case: O(n) (amortized O(1) per dictionary lookup/insert across n
    elements) when no valid pair exists or the pair is found at the end.
  * Average case: O(n) across n elements using a single pass with hash map
    lookups.
- Space Complexity & Rationale:
  * O(n) auxiliary space to store up to n elements in `seen`. I chose a
    hash map over a nested O(n^2) loop because trading O(n) memory for O(1)
    average lookup turns quadratic pair checking into linear time.
- Optimization Possibilities:
  * If `nums` is already sorted, a two-pointer approach reduces space to
    O(1) (though returning original indices would still require tracking or
    sorting index pairs).
- Trade-offs:
  * A two-pointer scan saves dictionary memory but requires sorted input or
    extra index metadata, whereas the hash map works on unsorted data in one
    pass at the cost of extra memory.
"""


# =====================================================================
# Challenge 2: First Non-Repeating Character (Original + Optimized)
# Given a string `s`, return the first character that appears exactly once,
# or `None` if no unique character exists or `s` is empty.
# =====================================================================
def first_unique_char_original(s):
    """Original two-pass frequency dictionary implementation."""
    if not s:
        return None
    freq = {}
    for ch in s:
        freq[ch] = freq.get(ch, 0) + 1
    for ch in s:
        if freq[ch] == 1:
            return ch
    return None


def first_unique_char(s):
    """Optimized implementation tracking counts and unique candidate indices."""
    # Optimization summary (compared to `first_unique_char_original`):
    # Instead of scanning the entire string a second time when `s` is long and
    # has many repeated characters, we track `counts` and prune any character
    # from `first_index` as soon as its count exceeds 1. For a fixed alphabet
    # size k (e.g., ASCII/lowercase letters), `min(first_index, key=first_index.get)`
    # checks at most k unique candidates rather than re-iterating all n characters
    # of `s` on a second pass.
    if not s:
        return None

    counts = {}
    first_index = {}

    for idx, ch in enumerate(s):
        counts[ch] = counts.get(ch, 0) + 1
        if counts[ch] == 1:
            first_index[ch] = idx
        else:
            first_index.pop(ch, None)

    if not first_index:
        return None

    return min(first_index, key=first_index.get)


"""
Complexity Analysis & Optimization Comparison — Problem 2 (`first_unique_char`):
- Best, Worst, and Average-Case Time Complexity:
  * Best case: O(1) on an empty string `""` (immediate guard return).
  * Worst case: O(n + k) where n = len(s) and k is the number of unique
    characters (k <= n; O(1) if alphabet size is bounded), since each character
    is processed once and `min` scans at most k entries.
  * Average case: O(n + k), linear in string length with amortized O(1) dict
    operations.
- Space Complexity & Rationale:
  * O(k) space (bounded by O(n) in the worst case where all characters are
    unique) across `counts` and `first_index`. Choosing dictionaries keeps
    lookups and removals fast without shifting elements in a list.
- Optimization & Trade-offs (vs. `first_unique_char_original`):
  * Both versions share O(n + k) time and O(k) space asymptotically, but
    `first_unique_char` avoids a full second pass over `s` by pruning
    repeated characters immediately and selecting the minimum index among
    surviving unique candidates. The trade-off is maintaining a second small
    dictionary (`first_index`) and calling `min()` over unique keys at the end.
"""


# =====================================================================
# Challenge 3: Balanced Brackets Validator
# Given a string `s` containing brackets/characters, return `True` if all
# `()`, `[]`, and `{}` pairs are properly closed and nested, else `False`.
# =====================================================================
def is_valid_brackets(s):
    """Return True if brackets in `s` are balanced and properly nested."""
    if not s:
        return True

    pairs = {")": "(", "]": "[", "}": "{"}
    openers = set(pairs.values())
    stack = []

    for ch in s:
        if ch in openers:
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()

    return len(stack) == 0


"""
Complexity Analysis — Problem 3 (`is_valid_brackets`):
- Best, Worst, and Average-Case Time Complexity:
  * Best case: O(1) when `s` is empty or fails immediately on the first
    unmatched closing bracket.
  * Worst case: O(n) where n = len(s), pushing and popping each character at
    most once.
  * Average case: O(n), single linear scan across the input string.
- Space Complexity & Rationale:
  * O(n) worst-case stack space when a string consists entirely of opening
    brackets (e.g., `"((((("`). A LIFO stack naturally models nested opening
    and closing delimiters in chronological order.
- Optimization Possibilities:
  * Early exit when a closing bracket arrives on an empty stack or mismatches
    the top of the stack already short-circuits invalid inputs.
- Trade-offs:
  * Using a stack requires up to O(n) auxiliary space but guarantees exact
    nesting order, unlike simple counter tracking which fails on interleaved
    mismatches like `"([)]"`.
"""


# =====================================================================
# Challenge 4: Maximum Subarray Sum (Kadane's Algorithm)
# Given a non-empty list of integers `nums` (or empty list), return the
# maximum sum of any contiguous non-empty subarray, or `None` if empty.
# =====================================================================
def max_subarray_sum(nums):
    """Return the maximum contiguous subarray sum using Kadane's algorithm."""
    if not nums:
        return None

    current_sum = nums[0]
    best_sum = nums[0]

    for val in nums[1:]:
        current_sum = max(val, current_sum + val)
        if current_sum > best_sum:
            best_sum = current_sum

    return best_sum


"""
Complexity Analysis — Problem 4 (`max_subarray_sum`):
- Best, Worst, and Average-Case Time Complexity:
  * Best case: O(1) when `nums` is empty (returns `None` immediately).
  * Worst case: O(n) where n = len(nums), inspecting each element once.
  * Average case: O(n), single pass computing running and global maxima.
- Space Complexity & Rationale:
  * O(1) auxiliary space using only `current_sum` and `best_sum`. Kadane's
    algorithm avoids O(n^2) subarray enumeration and O(n) prefix/DP arrays
    because the optimal subarray ending at index `i` depends only on `i - 1`.
- Optimization Possibilities:
  * Already time-optimal O(n) and space-optimal O(1) for finding the maximum
    subarray sum.
- Trade-offs:
  * Kadane's algorithm tracks the maximum sum cleanly in O(1) space, though
    returning the exact `(start, end)` slice indices requires a few extra
    tracking variables.
"""


# =====================================================================
# Challenge 5: Merge Overlapping Intervals
# Given a list of `[start, end]` intervals, return a new list of sorted,
# non-overlapping intervals covering the same ranges.
# =====================================================================
def merge_intervals(intervals):
    """Sort intervals by start time and merge overlapping or touching ranges."""
    if not intervals:
        return []

    sorted_iv = sorted(intervals, key=lambda iv: iv[0])
    merged = [list(sorted_iv[0])]

    for start, end in sorted_iv[1:]:
        if start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])

    return merged


"""
Complexity Analysis — Problem 5 (`merge_intervals`):
- Best, Worst, and Average-Case Time Complexity:
  * Best case: O(n log n) due to sorting `n` intervals (or O(1) if `intervals`
    is empty).
  * Worst case: O(n log n) where n = len(intervals), dominated by Timsort
    followed by a single O(n) merge pass.
  * Average case: O(n log n).
- Space Complexity & Rationale:
  * O(n) space for `sorted_iv` and `merged` output intervals. Sorting by
    `start` first ensures any overlapping intervals appear adjacently so a
    single pass can merge them in one sweep.
- Optimization Possibilities:
  * Sorting in-place (`intervals.sort(...)`) avoids allocating `sorted_iv`,
    though `merged` still uses up to O(n) output space.
- Trade-offs:
  * Sorting adds an O(n log n) cost instead of an O(n^2) pairwise overlap
    check, while keeping the merge pass simple, readable, and O(n).
"""


if __name__ == "__main__":
    # Problem 1 tests (including edge cases)
    assert two_sum([2, 7, 11, 15], 9) == (0, 1)
    assert two_sum([3, 3], 6) == (0, 1)
    assert two_sum([-4, 2, 8, -1], 7) == (2, 3)
    assert two_sum([], 5) is None
    assert two_sum([1], 2) is None
    assert two_sum([1, 2, 3], 100) is None

    # Problem 2 tests (verifying both original and optimized versions)
    for sample, expected in [
        ("leetcode", "l"),
        ("loveleetcode", "v"),
        ("aabb", None),
        ("", None),
        ("z", "z"),
        ("aabccbd", "d"),
    ]:
        assert first_unique_char_original(sample) == expected
        assert first_unique_char(sample) == expected

    # Problem 3 tests (including edge cases)
    assert is_valid_brackets("()[]{}") is True
    assert is_valid_brackets("(]") is False
    assert is_valid_brackets("([)]") is False
    assert is_valid_brackets("{[]}") is True
    assert is_valid_brackets("") is True
    assert is_valid_brackets("(((") is False
    assert is_valid_brackets(")") is False

    # Problem 4 tests (including edge cases)
    assert max_subarray_sum([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6
    assert max_subarray_sum([5]) == 5
    assert max_subarray_sum([-8, -3, -6, -2, -5]) == -2
    assert max_subarray_sum([]) is None
    assert max_subarray_sum([0, 0, 0]) == 0

    # Problem 5 tests (including edge cases)
    assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [
        [1, 6],
        [8, 10],
        [15, 18],
    ]
    assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]
    assert merge_intervals([]) == []
    assert merge_intervals([[5, 7]]) == [[5, 7]]
    assert merge_intervals([[10, 12], [1, 3], [2, 5]]) == [[1, 5], [10, 12]]

    print("All 5 challenge solutions and edge-case tests passed!")
