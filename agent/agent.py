import re
from typing import Tuple, List, Dict, Optional
from datetime import datetime

from .tools import execute_tool


# 上下文管理配置
MAX_HISTORY = 20
MAX_OUTPUT_LENGTH = 2000


def run_agent(
    user_input: str, 
    settings: Dict, 
    history: Optional[List[Dict]] = None
) -> Tuple[str, List[Dict]]:
    """
    运行 Agent，执行意图路由和工具调用
    
    Args:
        user_input: 用户输入
        settings: 配置字典
        history: 对话历史列表，每个元素包含 role 和 content
        
    Returns:
        (回答文本, 更新后的历史)
    """
    if history is None:
        history = []
    
    # 清理输入
    user_input = user_input.strip()
    if not user_input:
        return "请输入有效的问题或指令。", history
    
    # 意图路由
    intent = _route_intent(user_input)
    
    # 执行对应的工具
    result_text = ""
    
    if intent == "list":
        result_text = execute_tool("list_documents", {"limit": 20}, settings)
    elif intent == "read":
        # 提取可能的文档标识符
        identifier = _extract_identifier(user_input)
        if not identifier:
            result_text = "请指定要读取的文档名称或路径。"
        else:
            result_text = execute_tool("read_document", {"identifier": identifier}, settings)
    else:  # search
        # 提取查询
        query = _extract_query(user_input)
        if not query:
            result_text = "请提供搜索查询。"
        else:
            result_text = execute_tool("search_notes", {"query": query, "top_k": 5}, settings)
    
    # 截断过长输出
    if len(result_text) > MAX_OUTPUT_LENGTH:
        result_text = result_text[:MAX_OUTPUT_LENGTH] + "\n\n... (输出已截断)"
    
    # 更新历史
    history.append({
        "role": "user",
        "content": user_input,
        "timestamp": datetime.now().isoformat()
    })
    
    history.append({
        "role": "assistant",
        "content": result_text,
        "timestamp": datetime.now().isoformat()
    })
    
    # 保持历史在限制内
    if len(history) > MAX_HISTORY:
        history = history[-MAX_HISTORY:]
    
    return result_text, history


def _route_intent(text: str) -> str:
    """
    意图路由
    
    返回: "list", "read", 或 "search"
    """
    text_lower = text.lower()
    
    # 列出文档意图
    list_keywords = ["列", "列表", "list", "全部", "所有", "文档列表", "显示所有"]
    if any(keyword in text_lower for keyword in list_keywords):
        return "list"
    
    # 读取文档意图
    read_keywords = ["读", "打开", "read", "查看", "显示", "全文"]
    # 需要包含文档标识符的提示
    if any(keyword in text_lower for keyword in read_keywords):
        # 检查是否包含可能的文件名或标题
        if _extract_identifier(text):
            return "read"
    
    # 默认搜索
    return "search"


def _extract_identifier(text: str) -> Optional[str]:
    """
    从文本中提取文档标识符（路径或标题）
    """
    # 尝试匹配带扩展名的文件路径
    file_pattern = r'[a-zA-Z0-9_\-.]+\.(md|markdown|txt)'
    matches = re.findall(file_pattern, text, re.IGNORECASE)
    if matches:
        return matches[0]
    
    # 尝试匹配引号或书名号内的内容
    quoted_pattern = r'["\']([^"\']+)["\']|《([^》]+)》|「([^」]+)」'
    matches = re.findall(quoted_pattern, text)
    if matches:
        for match in matches:
            for group in match:
                if group:
                    return group
    
    # 尝试匹配"读/打开/查看"后面的内容
    read_patterns = [
        r'读[了取一下]?\s*([^\s，,。.！!？?]+)',
        r'打开\s*([^\s，,。.！!？?]+)',
        r'查看\s*([^\s，,。.！!？?]+)',
        r'显示\s*([^\s，,。.！!？?]+)',
    ]
    for pattern in read_patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()
    
    # 取最后一个可能的名词
    words = re.findall(r'[a-zA-Z\u4e00-\u9fff][a-zA-Z\u4e00-\u9fff0-9_.\-]*', text)
    if words:
        # 取最长的词作为可能的文档名
        return max(words, key=len)
    
    return None


def _extract_query(text: str) -> Optional[str]:
    """
    从文本中提取搜索查询
    """
    # 移除常见的问句前缀
    prefixes = [
        r'^[你您]知道\s*',
        r'^[我俺]之前记过\s*',
        r'^[我俺]有没有记过\s*',
        r'^搜索\s*',
        r'^查找\s*',
        r'^找一下\s*',
        r'^帮我搜[索一下]?\s*',
        r'^关于\s*',
        r'^查询\s*',
    ]
    
    cleaned = text
    for prefix in prefixes:
        cleaned = re.sub(prefix, '', cleaned, flags=re.IGNORECASE)
    
    # 移除问号
    cleaned = re.sub(r'[？?！!。.，,、\s]+$', '', cleaned)
    
    return cleaned.strip() or None
