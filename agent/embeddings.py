import hashlib
import math

def embed_tokens(tokens: list[str], dim: int = 256) -> list[float]:
    """
    把词元列表变成固定维度、归一化的向量。
    
    Args:
        tokens: 词元列表
        dim: 向量维度，默认256
        
    Returns:
        归一化后的向量，L2范数约等于1
    """
    if not tokens:
        return [0.0] * dim
    
    # 初始化向量
    vector = [0.0] * dim
    
    for token in tokens:
        # 使用 blake2b 生成摘要
        digest = hashlib.blake2b(token.encode('utf-8'), digest_size=8).digest()
        
        # 前4字节转为整数，定位维度
        idx = int.from_bytes(digest[:4], 'big') % dim
        
        # 第5字节的最低bit决定符号
        sign = 1 if (digest[4] & 1) == 0 else -1
        
        # 累加
        vector[idx] += sign
    
    # L2归一化
    norm = math.sqrt(sum(v * v for v in vector))
    if norm > 0:
        vector = [v / norm for v in vector]
    
    return vector