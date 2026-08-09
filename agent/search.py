import math
import re
from typing import List, Dict, Set
from .embeddings import embed_tokens
from .text import tokenize
from .storage import Storage


def search_notes(query: str, settings: dict, top_k: int = 5, alpha: float = 0.65) -> List[Dict]:
    """
    混合检索：向量相似度 + 关键词匹配
    
    Args:
        query: 查询字符串
        settings: 配置字典
        top_k: 返回结果数量
        alpha: 向量分权重，0-1之间
        
    Returns:
        搜索结果列表，每个结果包含 path, title, heading, snippet, score
    """
    storage = Storage(settings.get('db_path', 'data/agent.db'))
    
    # 1. 生成查询向量
    query_tokens = tokenize(query)
    if not query_tokens:
        return []
    
    query_vector = embed_tokens(query_tokens, dim=256)
    
    # 2. 获取所有分块
    all_chunks = storage.list_all_chunks()
    if not all_chunks:
        return []
    
    # 3. 计算每个分块的向量分与关键词分
    scored = []
    for chunk in all_chunks:
        # 向量相似度（余弦相似度）
        vector_score = _cosine_similarity(query_vector, chunk['embedding'])
        
        # 关键词得分
        keyword_score = _keyword_score(
            query_tokens,
            chunk['text'],
            chunk.get('heading', ''),
            chunk.get('title', '')
        )
        
        scored.append((vector_score, keyword_score, chunk))

    # 向量分可能是负值，先按 min-max 归一化到 0~1
    vmin = min(s for s, _, _ in scored)
    vmax = max(s for s, _, _ in scored)

    def _normalize_vector(value: float) -> float:
        if vmax <= vmin:
            return 0.0
        return (value - vmin) / (vmax - vmin)

    results = []
    for vector_score, keyword_score, chunk in scored:
        combined_score = alpha * _normalize_vector(vector_score) + (1 - alpha) * keyword_score
        if combined_score <= 0:
            continue
        
        results.append({
            'path': chunk['path'],
            'title': chunk['title'] or chunk['path'],
            'heading': chunk.get('heading', ''),
            'snippet': _make_snippet(chunk['text']),
            'score': combined_score
        })
    
    # 4. 按总分排序并返回 top_k
    results.sort(key=lambda x: x['score'], reverse=True)
    return results[:top_k]


def _cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """计算两个向量的余弦相似度"""
    if not vec1 or not vec2 or len(vec1) != len(vec2):
        return 0.0
    
    # 计算点积
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    
    # 向量已经归一化，所以点积就是余弦相似度
    # 但为了安全，还是计算范数
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)


def _keyword_score(query_tokens: List[str], text: str, heading: str = '', title: str = '') -> float:
    """
    计算关键词得分
    
    策略：
    - 正文匹配：每个词元出现次数
    - 标题加权：标题匹配权重翻倍
    - 文件名加权：文件名匹配权重翻倍
    """
    # 转为小写进行匹配
    text_lower = text.lower()
    heading_lower = heading.lower()
    title_lower = title.lower()
    
    score = 0.0
    
    for token in query_tokens:
        token_lower = token.lower()
        
        # 正文匹配
        text_count = text_lower.count(token_lower)
        score += text_count
        
        # 标题匹配（加权）
        if heading_lower and token_lower in heading_lower:
            score += 2.0  # 标题匹配加权
        
        # 文件名匹配（加权）
        if title_lower and token_lower in title_lower:
            score += 2.0  # 文件名匹配加权
    
    # 归一化到 0-1（使用sigmoid-like函数）
    # 使用 1 - 1/(1+score) 来压缩
    if score > 0:
        return 1.0 - 1.0 / (1.0 + score * 0.5)
    return 0.0


def _make_snippet(text: str, max_chars: int = 120) -> str:
    """生成摘要，取开头部分，替换换行为空格"""
    # 去除首尾空白
    text = text.strip()
    
    # 替换换行为空格
    text = text.replace('\n', ' ').replace('\r', ' ')
    
    # 压缩多个空格
    text = re.sub(r'\s+', ' ', text)
    
    # 截取指定长度
    if len(text) > max_chars:
        # 尝试在单词边界截断
        snippet = text[:max_chars]
        # 找到最后一个空格位置
        last_space = snippet.rfind(' ')
        if last_space > max_chars * 0.7:  # 如果空格位置不太靠前
            snippet = snippet[:last_space]
        snippet += '...'
    else:
        snippet = text
    
    return snippet
