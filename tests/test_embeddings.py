import pytest
import hashlib
import math
from agent.embeddings import embed_tokens


def test_embed_tokens_dimension():
    """测试向量维度正确"""
    tokens = ["hello", "world"]
    vec = embed_tokens(tokens, dim=256)
    assert len(vec) == 256
    
    vec2 = embed_tokens(tokens, dim=128)
    assert len(vec2) == 128


def test_embed_tokens_normalized():
    """测试L2归一化"""
    tokens = ["test", "embedding", "vector"]
    vec = embed_tokens(tokens, dim=256)
    
    # 计算L2范数
    norm = math.sqrt(sum(v * v for v in vec))
    assert abs(norm - 1.0) < 1e-10


def test_embed_tokens_deterministic():
    """测试确定性：相同输入产生相同输出"""
    tokens = ["apple", "banana", "cherry"]
    vec1 = embed_tokens(tokens)
    vec2 = embed_tokens(tokens)
    
    assert vec1 == vec2
    
    # 测试不同输入产生不同输出
    tokens2 = ["apple", "banana", "orange"]
    vec3 = embed_tokens(tokens2)
    assert vec1 != vec3


def test_embed_tokens_empty():
    """测试空词元返回零向量"""
    vec = embed_tokens([])
    assert len(vec) == 256
    assert all(v == 0.0 for v in vec)
    
    vec2 = embed_tokens([], dim=512)
    assert len(vec2) == 512
    assert all(v == 0.0 for v in vec2)


def test_embed_tokens_same_token_consistent():
    """测试同一token的符号和位置一致"""
    token = "same"
    vec1 = embed_tokens([token], dim=256)
    vec2 = embed_tokens([token], dim=256)
    
    # 应该完全一致
    assert vec1 == vec2
    
    # 验证只有一个非零元素（一个token只能影响一个维度）
    nonzero = [v for v in vec1 if abs(v) > 1e-10]
    assert len(nonzero) == 1


def test_embed_tokens_single_token_normalized():
    """测试单个token归一化后只有一个维度有值且为1或-1"""
    token = "single"
    vec = embed_tokens([token], dim=256)
    
    # 只有一个非零值
    nonzero_indices = [i for i, v in enumerate(vec) if abs(v) > 1e-10]
    assert len(nonzero_indices) == 1
    
    # 值应该是1或-1
    value = vec[nonzero_indices[0]]
    assert abs(value) == 1.0


def test_embed_tokens_deterministic_complex():
    """测试复杂输入确定性"""
    tokens = ["hello", "world", "你好", "世界", "test123"]
    vec1 = embed_tokens(tokens)
    vec2 = embed_tokens(tokens)
    
    assert vec1 == vec2