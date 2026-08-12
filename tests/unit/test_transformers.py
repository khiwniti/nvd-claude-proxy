from __future__ import annotations

import time

from nvd_claude_proxy.translators.transformers import CharFixerTransformer


def test_char_fixer_strips_invalid_controls_and_keeps_valid():
    transformer = CharFixerTransformer()
    raw = "Hello\x00World\tKeep\nThis\rAnd\x1fStripThis\x10"
    expected = "HelloWorld\tKeep\nThis\rAndStripThis"
    assert transformer._fix_value(raw) == expected


def test_char_fixer_recursive_structure():
    transformer = CharFixerTransformer()
    raw_dict = {
        "text": "Hello\x00",
        "nested_list": ["World\x1f", "Keep\n"],
        "nested_dict": {"key": "Value\x08"},
    }
    expected = {
        "text": "Hello",
        "nested_list": ["World", "Keep\n"],
        "nested_dict": {"key": "Value"},
    }
    assert transformer._fix_value(raw_dict) == expected


def test_char_fixer_performance_boost():
    transformer = CharFixerTransformer()
    # Large payload representing a tool result or file content
    large_str = ("A" * 5000 + "\x00" + "B" * 5000 + "\x1f" + "C" * 5000) * 5  # 75KB string

    start_time = time.perf_counter()
    result = transformer._fix_value(large_str)
    duration = time.perf_counter() - start_time

    # Ensure all controls are stripped
    assert "\x00" not in result
    assert "\x1f" not in result
    # It should take less than 0.05s (usually < 0.005s) for regex to process a 75KB string
    assert duration < 0.05
