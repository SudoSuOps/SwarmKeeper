"""Tests for tokenizer."""

from swarmkeeper.tokenizer import count_tokens, truncate_to_tokens


class TestCountTokens:
    def test_basic(self):
        tokens = count_tokens("hello world")
        assert tokens > 0

    def test_empty(self):
        tokens = count_tokens("")
        assert tokens >= 0

    def test_longer_text_more_tokens(self):
        short = count_tokens("hello")
        long = count_tokens("hello world this is a longer text with many words")
        assert long > short


class TestTruncate:
    def test_short_text_unchanged(self):
        text = "short text"
        result = truncate_to_tokens(text, max_tokens=100)
        assert result == text

    def test_truncation(self):
        text = " ".join(["word"] * 500)
        result = truncate_to_tokens(text, max_tokens=10)
        assert len(result) < len(text)
