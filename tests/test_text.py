import unittest

from agent.text import chunk_text, tokenize


def common_overlap(a: str, b: str) -> int:
    for n in range(min(len(a), len(b)), 0, -1):
        if a[-n:] == b[:n]:
            return n
    return 0


def merge(chunks: list[str], overlap: int) -> str:
    result = chunks[0]
    for chunk in chunks[1:]:
        result += chunk[overlap:]
    return result


class TokenizeTests(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(tokenize(""), [])

    def test_english_lowercase(self):
        tokens = set(tokenize("Hello World"))
        self.assertEqual(tokens, {"hello", "world"})

    def test_chinese_unigrams_and_bigrams(self):
        tokens = set(tokenize("机器学习"))
        expected = {"机", "器", "学", "习", "机器", "器学", "学习"}
        self.assertEqual(tokens, expected)

    def test_punctuation_ignored(self):
        tokens = set(tokenize("Hello, 世界！"))
        self.assertEqual(tokens, {"hello", "世", "界", "世界"})


class ChunkTests(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(chunk_text("", 100, 20), [])

    def test_short_text_unchanged(self):
        self.assertEqual(chunk_text("短文本", 100, 20), ["短文本"])

    def test_long_text_chunks(self):
        text = "".join(
            f"第{i}条笔记记录向量检索、分块策略和工具调用的设计心得。"
            for i in range(1, 60)
        )
        chunks = chunk_text(text, max_chars=100, overlap=20)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 100 for c in chunks))
        self.assertGreaterEqual(common_overlap(chunks[0], chunks[1]), 20)
        self.assertEqual(merge(chunks, 20), text)

    def test_early_break_no_tiny_chunks(self):
        text = "AB\n" + "C" * 200
        chunks = chunk_text(text, max_chars=100, overlap=20)
        self.assertEqual([len(c) for c in chunks], [100, 100, 43])
        self.assertEqual(merge(chunks, 20), text)


if __name__ == "__main__":
    unittest.main()
