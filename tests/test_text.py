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


def test_tokenize_empty_text():
    assert tokenize("") == []


def test_tokenize_english_lowercase():
    assert set(tokenize("Hello World")) == {"hello", "world"}


def test_tokenize_chinese_unigrams_and_bigrams():
    expected = {"机", "器", "学", "习", "机器", "器学", "学习"}
    assert set(tokenize("机器学习")) == expected


def test_tokenize_punctuation_ignored():
    assert set(tokenize("Hello, 世界！")) == {"hello", "世", "界", "世界"}


def test_chunk_empty_text():
    assert chunk_text("", 100, 20) == []


def test_chunk_short_text_unchanged():
    assert chunk_text("短文本", 100, 20) == ["短文本"]


def test_chunk_long_text_chunks():
    text = "".join(
        f"第{i}条笔记记录向量检索、分块策略和工具调用的设计心得。"
        for i in range(1, 60)
    )
    chunks = chunk_text(text, max_chars=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)
    assert common_overlap(chunks[0], chunks[1]) >= 20
    assert merge(chunks, 20) == text


def test_chunk_early_break_no_tiny_chunks():
    text = "AB\n" + "C" * 200
    chunks = chunk_text(text, max_chars=100, overlap=20)
    assert [len(c) for c in chunks] == [100, 100, 43]
    assert merge(chunks, 20) == text
