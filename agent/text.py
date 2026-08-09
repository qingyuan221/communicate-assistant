import re

def tokenize(text: str) -> list[str]:
    """极简版分词"""
    if not text:
        return []
    
    # 提取所有词元
    words = re.findall(r'[a-zA-Z0-9_]+|[\u4e00-\u9fff]', text)
    result = []
    cn = []
    
    for w in words:
        if w[0].isalnum() and not re.match(r'[\u4e00-\u9fff]', w):
            if cn:
                result += cn + [cn[i]+cn[i+1] for i in range(len(cn)-1)]
                cn = []
            result.append(w.lower())
        else:
            cn.append(w)
    
    if cn:
        result += cn + [cn[i]+cn[i+1] for i in range(len(cn)-1)]
    
    return result


def chunk_text(text: str, max_chars: int = 600, overlap: int = 80) -> list[str]:
    """极简版分块"""
    if not text:
        return []

    if len(text) <= max_chars:
        return [text]
    
    chunks = []
    start = 0
    separators = "\n。！？.!?，, "
    
    while start < len(text):
        end = min(start + max_chars, len(text))
        
        if end == len(text):
            chunks.append(text[start:])
            break
        
        # 找到窗口内最靠后的自然断点
        cut = -1
        for sep in separators:
            pos = text.rfind(sep, start, end)
            if pos > cut:
                cut = pos
        
        # 断点太靠近窗口起点时忽略，避免反复切到同一个位置
        if cut != -1 and cut - start >= overlap:
            end = cut + 1
        
        chunks.append(text[start:end])
        start = max(end - overlap, start + 1)  # 确保前进
    
    return chunks
