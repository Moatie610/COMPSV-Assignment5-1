"""Performance Engineering Lab: Five Utility Algorithms & Complexity Analysis."""


# ============================================================================
# Problem 1: First Non-Repeating Character in a Stream / String
# Given a string `s`, return the first character that appears once, or None.
# ============================================================================
def first_unique_char(s):
    if not isinstance(s, str):
        raise TypeError("Expected a string for s.")
    if not s:
        return None

    freq = {}
    for ch in s:
        freq[ch] = freq.get(ch, 0) + 1

    for ch in s:
        if freq[ch] == 1:
            return ch

    return None


"""
Performance Analysis — Problem 1 (first_unique_char):
- Best-case, worst-case, and average-case time complexity: All three cases run
  in O(n) time where n is the length of s, because we make two linear passes
  (one to count character frequencies and one to find the first count of 1).
  Even if the first character is unique, we still build the frequency map across
  the string in this two-pass design.
- Space complexity & design choice: O(k) auxiliary space, where k is the number
  of distinct characters (bounded by a constant alphabet size in practice, such
  as ASCII/Unicode). I chose a hash map (`dict`) because O(1) average lookup
  avoids an O(n^2) nested scan over repeated characters.
- Can it be optimized? Yes—for small or fixed alphabets, a fixed-size array can
  reduce hash/dict overhead, or a single pass with an ordered structure can stop
  early if streaming latency matters.
- Trade-offs: A fixed array only works cleanly for known character ranges and
  wastes space for wide Unicode sets, while early exit can still scan the full
  input when no unique character exists.
"""


# ============================================================================
# Problem 2: Find Two Indices That Sum to Target
# Given a list of numbers `nums` and a `target`, return [i, j] (i < j) where
# nums[i] + nums[j] == target, or None if no pair exists.
# ============================================================================
def find_two_sum(nums, target):
    if not isinstance(nums, list):
        raise TypeError("Expected a list for nums.")
    if not isinstance(target, (int, float)) or isinstance(target, bool):
        raise TypeError("Expected a numeric target (int or float).")

    seen = {}
    for idx, val in enumerate(nums):
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            raise TypeError("All elements in nums must be numeric (int or float).")

        complement = target - val
        if complement in seen:
            return [seen[complement], idx]

        if val not in seen:
            seen[val] = idx

    return None


"""
Performance Analysis — Problem 2 (find_two_sum):
- Best-case, worst-case, and average-case time complexity: Best case is O(1)
  if the matching pair is found on the second element. Worst-case and average-case
  time complexity are both O(n), since a single pass checks each element once
  with O(1) average dictionary lookups.
- Space complexity & design choice: O(n) worst-case space for the `seen`
  dictionary when no match is found until the end or at all. I chose a hash map
  so we avoid O(n^2) brute-force pair checks and preserve original indices
  without sorting the input list.
- Can it be optimized? If the list were already sorted and indices did not
  matter, a two-pointer approach would use O(1) space.
- Trade-offs: Sorting first takes O(n log n) time and scrambles original indices,
  whereas the hash map uses O(n) memory to keep O(n) time and original indices.
"""


# ============================================================================
# Problem 3: Maximum Sum of a Contiguous Subarray of Size k (Sliding Window)
# Given a list of numbers `nums` and positive integer `k`, return the maximum
# sum of any contiguous subarray of length `k`, or None if len(nums) < k.
# ============================================================================
def max_subarray_sum_k(nums, k):
    if not isinstance(nums, list):
        raise TypeError("Expected a list for nums.")
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("Expected k to be a positive integer.")

    for val in nums:
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            raise TypeError("All elements in nums must be numeric (int or float).")

    if len(nums) < k:
        return None

    window_sum = sum(nums[:k])
    max_sum = window_sum

    for idx in range(k, len(nums)):
        window_sum += nums[idx] - nums[idx - k]
        if window_sum > max_sum:
            max_sum = window_sum

    return max_sum


"""
Performance Analysis — Problem 3 (max_subarray_sum_k):
- Best-case, worst-case, and average-case time complexity: All cases run in
  O(n) time (after input validation), because initializing the first window
  takes O(k) and sliding the window across the remaining n - k items adds one
  element and subtracts one outgoing element in O(1) per step.
- Space complexity & design choice: O(1) auxiliary space beyond the input list.
  I chose a fixed-size sliding window because recomputing each subarray sum from
  scratch would take O(n * k) time, whereas incremental updates keep runtime
  strictly linear.
- Can it be optimized? Time complexity is already asymptotically optimal at
  O(n) for arbitrary window sizes; for streaming inputs of unbounded length, a
  deque/ring buffer of size k can maintain the rolling window.
- Trade-offs: Floating-point inputs can accumulate tiny rounding drift over
  very long sliding windows compared with periodic full window recomputation.
"""


# ============================================================================
# Problem 4: Balanced Brackets / Delimiter Validator
# Given a string `expr`, return True if brackets (), [], {} are balanced.
# ============================================================================
def is_balanced(expr):
    if not isinstance(expr, str):
        raise TypeError("Expected a string for expr.")

    stack = []
    matching_open = {")": "(", "]": "[", "}": "{"}

    for ch in expr:
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack[-1] != matching_open[ch]:
                return False
            stack.pop()

    return len(stack) == 0


"""
Performance Analysis — Problem 4 (is_balanced):
- Best-case, worst-case, and average-case time complexity: Best case is O(1)
  when an immediate mismatch or closing bracket occurs at the start; worst-case
  and average-case time complexity are O(n) as each character is pushed and popped
  at most once (O(1) amortized stack operations).
- Space complexity & design choice: O(n) worst-case space when all n characters
  are opening brackets. A LIFO stack is the natural fit because the most
  recently opened bracket must close first.
- Can it be optimized? For pure single-bracket streams (only '(' and ')'), a
  single integer counter reduces space from O(n) to O(1).
- Trade-offs: A simple counter cannot distinguish mismatched bracket types like
  "([)]", so the stack's O(n) memory is required for multi-type validation.
"""


# ============================================================================
# Problem 5: Remove Duplicates While Preserving First-Seen Order (OPTIMIZED)
# Given a list `items`, return a new list of unique elements in order of
# first appearance.
# ============================================================================
def deduplicate_original(items):
    """Original baseline using list membership checks (`item not in result`)."""
    if not isinstance(items, list):
        raise TypeError("Expected a list for items.")

    result = []
    for item in items:
        if item not in result:
            result.append(item)
    return result


def deduplicate_optimized(items):
    """Refactored O(n) solution using a hash set (`seen`) for O(1) lookups."""
    if not isinstance(items, list):
        raise TypeError("Expected a list for items.")

    seen = set()
    result = []
    for item in items:
        # Optimization: check membership in a set (O(1) average) instead of
        # scanning `result` (O(n)), reducing overall time from O(n^2) to O(n).
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


"""
Performance Analysis — Problem 5 (deduplicate_optimized vs. deduplicate_original):
- Best-case, worst-case, and average-case time complexity:
  * Original (`deduplicate_original`): O(n) when all elements are identical
    (result stays size 1), but O(n^2) worst-case and average-case when many
    unique elements exist because `item not in result` scans a growing list.
  * Optimized (`deduplicate_optimized`): O(n) across best, average, and worst
    cases because `set` lookup and insertion take O(1) average time per item.
- Space complexity & design choice:
  * Original: O(u) auxiliary space for `result` (where u is unique items).
  * Optimized: O(u) space for both `seen` and `result` (roughly 2x the unique
    item storage of `result` alone) in exchange for eliminating quadratic scans.
- Comparison & Optimization Summary: Replacing `item not in result` with a
  `seen` set turns a potential O(n^2) bottleneck into an O(n) single-pass
  algorithm at the cost of modest extra hash-set memory.
- Trade-offs: Elements must be hashable to enter a `set` (raising `TypeError`
  for unhashable items like lists or dicts), and hash sets use more memory per
  element than plain lists.
"""


# ============================================================================
# Test Suite (Normal Cases + Edge Cases)
# ============================================================================
if __name__ == "__main__":
    # Problem 1 tests
    assert first_unique_char("swiss") == "w"
    assert first_unique_char("aabbcc") is None
    assert first_unique_char("") is None
    assert first_unique_char("z") == "z"

    # Problem 2 tests
    assert find_two_sum([2, 7, 11, 15], 9) == [0, 1]
    assert find_two_sum([3, 2, 4], 6) == [1, 2]
    assert find_two_sum([1, 2, 3], 99) is None
    assert find_two_sum([], 5) is None
    assert find_two_sum([5], 10) is None

    # Problem 3 tests
    assert max_subarray_sum_k([1, 4, 2, 10, 23, 3, 1, 0, 20], 4) == 39
    assert max_subarray_sum_k([-2, -8, -1, -5], 2) == -3
    assert max_subarray_sum_k([10, 20], 3) is None

    # Problem 4 tests
    assert is_balanced("({[]})") is True
    assert is_balanced("([)]") is False
    assert is_balanced("(((") is False
    assert is_balanced("") is True

    # Problem 5 tests
    sample_items = [4, 2, 4, 7, 2, 9, 7, 1]
    assert deduplicate_original(sample_items) == [4, 2, 7, 9, 1]
    assert deduplicate_optimized(sample_items) == [4, 2, 7, 9, 1]
    assert deduplicate_optimized([]) == []
    assert deduplicate_optimized([5, 5, 5]) == [5]

    print("All 5 problems and edge-case tests passed!")
