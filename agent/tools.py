import re
from typing import Dict, List, Any, Optional
from pathlib import Path

from .search import search_notes
from .storage import Storage


# OpenAI 风格的工具定义
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_notes",
            "description": "检索本地笔记，返回最相关的片段。适用于查找特定主题、概念或关键词相关内容。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索查询词或短语"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回结果数量，默认5",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "列出所有已索引的文档。用于查看笔记库中有哪些文件。",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "返回文档数量限制，默认20",
                        "default": 20
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_document",
            "description": "读取指定文档的内容。需要提供文档路径或标题进行定位。",
            "parameters": {
                "type": "object",
                "properties": {
                    "identifier": {
                        "type": "string",
                        "description": "文档的路径或标题"
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "读取的最大字符数，默认2000",
                        "default": 2000
                    }
                },
                "required": ["identifier"]
            }
        }
    }
]


def execute_tool(name: str, args: Dict[str, Any], settings: Dict) -> str:
    """
    根据工具名调用实现，统一返回文本结果
    
    Args:
        name: 工具名称
        args: 工具参数
        settings: 配置字典
        
    Returns:
        工具执行的文本结果
    """
    if name == "search_notes":
        return _execute_search(args, settings)
    elif name == "list_documents":
        return _execute_list(args, settings)
    elif name == "read_document":
        return _execute_read(args, settings)
    else:
        return f"未知工具: {name}"


def _execute_search(args: Dict[str, Any], settings: Dict) -> str:
    """执行搜索工具"""
    query = args.get("query", "").strip()
    if not query:
        return "搜索查询不能为空"
    
    top_k = args.get("top_k", 5)
    
    results = search_notes(query, settings, top_k=top_k)
    
    if not results:
        return f"没有找到与 '{query}' 相关的内容"
    
    # 格式化输出
    output_lines = [f"找到 {len(results)} 条相关结果:\n"]
    
    for i, result in enumerate(results, 1):
        title = result.get('title', '无标题')
        heading = result.get('heading', '')
        snippet = result.get('snippet', '')
        score = result.get('score', 0)
        path = result.get('path', '')
        
        # 标题显示
        display_title = f"{title} > {heading}" if heading else title
        
        output_lines.append(f"{i}. {display_title}")
        output_lines.append(f"   相关度: {score:.3f}")
        output_lines.append(f"   路径: {path}")
        output_lines.append(f"   片段: {snippet}")
        output_lines.append("")
    
    return "\n".join(output_lines)


def _execute_list(args: Dict[str, Any], settings: Dict) -> str:
    """执行列出文档工具"""
    limit = args.get("limit", 20)
    
    storage = Storage(settings.get('db_path', 'data/agent.db'))
    files = storage.list_files(limit=limit)
    
    if not files:
        return "还没有索引任何文档"
    
    output_lines = [f"已索引文档 (共 {len(files)} 个):\n"]
    
    for i, file in enumerate(files, 1):
        path = file.get('path', '')
        title = file.get('title', '') or Path(path).stem
        size = file.get('size', 0)
        indexed_at = file.get('indexed_at', 0)
        
        # 格式化文件大小
        size_str = _format_size(size)
        
        output_lines.append(f"{i}. {title}")
        output_lines.append(f"   路径: {path}")
        output_lines.append(f"   大小: {size_str}")
        output_lines.append("")
    
    return "\n".join(output_lines)


def _execute_read(args: Dict[str, Any], settings: Dict) -> str:
    """执行读取文档工具"""
    identifier = args.get("identifier", "").strip()
    if not identifier:
        return "请提供文档路径或标题"
    
    max_chars = args.get("max_chars", 2000)
    
    storage = Storage(settings.get('db_path', 'data/agent.db'))
    
    # 先按路径查找
    file_info = storage.file_by_path(identifier)
    
    # 如果找不到，按文件名、路径或标题模糊查找
    if not file_info:
        identifier_lower = identifier.lower()
        files = storage.list_files(limit=1000)
        for f in files:
            path = f.get('path', '')
            title = f.get('title', '') or ''
            path_lower = path.lower()
            title_lower = title.lower()
            if (
                identifier_lower == path_lower
                or identifier_lower in path_lower
                or Path(path_lower).name == identifier_lower
                or identifier_lower == title_lower
                or identifier_lower in title_lower
            ):
                file_info = f
                break
    
    if not file_info:
        return f"找不到文档: {identifier}"
    
    # 获取文档内容
    chunks = storage.get_file_chunks(file_info['id'])
    if not chunks:
        return f"文档 '{identifier}' 没有内容"
    
    # 合并所有分块内容
    full_text = "\n\n".join([chunk['text'] for chunk in chunks])
    
    # 截断
    if len(full_text) > max_chars:
        truncated = full_text[:max_chars]
        # 尝试在段落边界截断
        last_para = truncated.rfind('\n\n')
        if last_para > max_chars * 0.7:
            truncated = truncated[:last_para]
        full_text = truncated + f"\n\n... (内容已截断，共 {len(full_text)} 字符)"
    
    # 格式化输出
    title = file_info.get('title', '') or Path(file_info['path']).stem
    path = file_info.get('path', '')
    
    output = f"文档: {title}\n"
    output += f"路径: {path}\n"
    output += f"大小: {_format_size(file_info.get('size', 0))}\n"
    output += f"分块数: {len(chunks)}\n"
    output += "-" * 50 + "\n"
    output += full_text
    
    return output


def _format_size(size: int) -> str:
    """格式化文件大小"""
    if size < 1024:
        return f"{size}B"
    elif size < 1024 * 1024:
        return f"{size / 1024:.1f}KB"
    else:
        return f"{size / (1024 * 1024):.1f}MB"
