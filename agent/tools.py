import re
import shutil
from typing import Dict, List, Any, Optional
from pathlib import Path
from datetime import datetime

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
    },
    {
        "type": "function",
        "function": {
            "name": "archive_document",
            "description": "归档指定的文档，将其移动到 archive 目录。",
            "parameters": {
                "type": "object",
                "properties": {
                    "identifier": {
                        "type": "string",
                        "description": "文档的路径或标题"
                    },
                    "destination": {
                        "type": "string",
                        "description": "归档目标目录，默认 archive",
                        "default": "archive"
                    },
                    "apply": {
                        "type": "boolean",
                        "description": "是否真正执行归档。False 时只预览计划。",
                        "default": False
                    }
                },
                "required": ["identifier"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_document",
            "description": "对文档进行摘要，提取最重要的句子。",
            "parameters": {
                "type": "object",
                "properties": {
                    "identifier": {
                        "type": "string",
                        "description": "文档的路径或标题"
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "摘要的最大字符数，默认600",
                        "default": 600
                    },
                    "write": {
                        "type": "boolean",
                        "description": "是否将摘要写入文件。False 时只返回摘要文本。",
                        "default": False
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
    elif name == "archive_document":
        return _execute_archive(args, settings)
    elif name == "summarize_document":
        return _execute_summarize(args, settings)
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

    file_info = _find_document(identifier, storage)
    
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


def _execute_archive(args: Dict[str, Any], settings: Dict) -> str:
    """
    执行归档工具
    
    安全要求：
    - apply=False 只打印计划
    - 目标已存在时自动加序号
    - 校验目标路径在 archive 目录内
    - apply=True 时记录 undo_payload
    - dry-run 不写日志
    """
    identifier = args.get("identifier", "").strip()
    if not identifier:
        return "请提供文档路径或标题"
    
    destination = args.get("destination", "archive")
    apply = args.get("apply", False)
    
    storage = Storage(settings.get('db_path', 'data/agent.db'))
    notes_dir = settings.get('notes_dir', 'notes/')
    
    # 查找文档
    file_info = _find_document(identifier, storage)
    if not file_info:
        return f"找不到文档: {identifier}"
    
    source_path = Path(file_info['path']).resolve()
    
    # 检查源文件是否存在
    if not source_path.exists():
        return f"源文件不存在: {source_path}"
    
    # 检查源文件是否在 notes_dir 内
    notes_path = Path(notes_dir).resolve()
    try:
        source_path.relative_to(notes_path)
    except ValueError:
        return f"文件不在笔记目录内: {source_path}"
    
    # 构建目标路径，归档目录默认相对笔记目录
    archive_root = (Path(destination) if Path(destination).is_absolute() else notes_path / destination).resolve()

    # 安全校验：归档目录必须位于笔记目录内，防止路径逃逸
    try:
        archive_root.relative_to(notes_path)
    except ValueError:
        return f"目标路径不在 archive 目录内: {archive_root}"

    rel_path = source_path.relative_to(notes_path)
    dest_path = archive_root / rel_path
    
    # 如果是预览模式
    if not apply:
        result = f"[预览] 归档计划:\n"
        result += f"  源文件: {source_path}\n"
        result += f"  目标路径: {dest_path}\n"
        if dest_path.exists():
            result += f"  注意: 目标已存在，将自动加序号\n"
        result += f"  操作: 移动文件并更新数据库记录\n"
        result += f"  提示: 设置 apply=True 执行归档"
        return result
    
    # 执行归档
    # 确保目标目录存在
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 如果目标已存在，自动加序号
    final_dest_path = dest_path
    if final_dest_path.exists():
        counter = 1
        stem = dest_path.stem
        suffix = dest_path.suffix
        while True:
            new_name = f"{stem}_{counter}{suffix}"
            final_dest_path = dest_path.parent / new_name
            if not final_dest_path.exists():
                break
            counter += 1
    
    # 记录旧路径用于撤销
    old_path = str(source_path)
    new_path = str(final_dest_path)
    
    try:
        # 移动文件
        shutil.move(str(source_path), str(final_dest_path))
        
        # 更新数据库
        # 删除旧记录
        storage.delete_file(old_path)
        
        # 重新摄入文件到新位置
        from .ingest import _process_file
        _process_file(final_dest_path, storage, settings)
        
        # 记录操作日志
        storage.log_action(
            kind='archive',
            payload={
                'old_path': old_path,
                'new_path': new_path,
                'destination': destination,
                'file_id': file_info['id'],
                'title': file_info.get('title', '')
            },
            undo_payload={
                'action': 'restore',
                'old_path': old_path,
                'new_path': new_path,
                'file_id': file_info['id']
            }
        )
        
        result = f"归档成功:\n"
        result += f"  源: {old_path}\n"
        result += f"  目标: {new_path}\n"
        result += f"  已更新索引"
        return result
        
    except Exception as e:
        return f"归档失败: {e}"


def _execute_summarize(args: Dict[str, Any], settings: Dict) -> str:
    """
    执行摘要工具
    
    用 tokenize 给句子打分，选分最高的几句按原文顺序拼成摘要
    """
    identifier = args.get("identifier", "").strip()
    if not identifier:
        return "请提供文档路径或标题"
    
    max_chars = args.get("max_chars", 600)
    write = args.get("write", False)
    
    storage = Storage(settings.get('db_path', 'data/agent.db'))
    notes_dir = settings.get('notes_dir', 'notes/')
    
    # 查找文档
    file_info = _find_document(identifier, storage)
    if not file_info:
        return f"找不到文档: {identifier}"
    
    # 获取文档内容
    chunks = storage.get_file_chunks(file_info['id'])
    if not chunks:
        return f"文档 '{identifier}' 没有内容"
    
    # 合并所有分块内容
    full_text = "\n\n".join([chunk['text'] for chunk in chunks])
    
    # 生成摘要
    summary = _extract_summary(full_text, max_chars)
    
    # 如果 write=False，只返回摘要文本
    if not write:
        result = f"摘要 (共 {len(summary)} 字符):\n"
        result += "-" * 50 + "\n"
        result += summary
        return result
    
    # 写入摘要文件
    summaries_dir = Path(settings.get('data_dir', '.agent_data')) / 'summaries'
    summaries_dir.mkdir(parents=True, exist_ok=True)
    
    # 生成摘要文件名
    file_title = file_info.get('title', '') or Path(file_info['path']).stem
    summary_filename = f"{file_title}.summary.md"
    summary_path = summaries_dir / summary_filename
    
    # 如果已存在，加序号
    if summary_path.exists():
        counter = 1
        stem = summary_filename
        while True:
            new_name = f"{file_title}_{counter}.summary.md"
            summary_path = summaries_dir / new_name
            if not summary_path.exists():
                break
            counter += 1
    
    # 写入摘要
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f"# 摘要: {file_title}\n\n")
        f.write(f"生成时间: {datetime.now().isoformat()}\n")
        f.write(f"源文件: {file_info['path']}\n")
        f.write(f"摘要长度: {len(summary)} 字符\n\n")
        f.write("-" * 50 + "\n\n")
        f.write(summary)
    
    # 记录操作日志
    storage.log_action(
        kind='summarize',
        payload={
            'file_id': file_info['id'],
            'path': file_info['path'],
            'title': file_title,
            'summary_path': str(summary_path),
            'summary_length': len(summary),
            'max_chars': max_chars
        },
        undo_payload={
            'action': 'remove_summary',
            'summary_path': str(summary_path)
        }
    )
    
    result = f"摘要已保存:\n"
    result += f"  文件: {file_info['path']}\n"
    result += f"  摘要: {summary_path}\n"
    result += f"  长度: {len(summary)} 字符\n"
    result += "\n" + "-" * 50 + "\n\n"
    result += summary
    
    return result


def _format_size(size: int) -> str:
    """格式化文件大小"""
    if size < 1024:
        return f"{size}B"
    elif size < 1024 * 1024:
        return f"{size / 1024:.1f}KB"
    else:
        return f"{size / (1024 * 1024):.1f}MB"


def _find_document(identifier: str, storage: Storage) -> Optional[Dict]:
    """
    查找文档：先按路径，再按标题
    
    Returns:
        文件信息字典或 None
    """
    # 先按路径精确查找
    file_info = storage.file_by_path(identifier)
    if file_info:
        return file_info

    # 再按文件名、路径或标题模糊查找（路径统一为正斜杠，兼容 Windows）
    identifier_lower = Path(identifier).as_posix().lower()
    for f in storage.list_files(limit=1000):
        path = f.get('path', '')
        title = f.get('title', '') or ''
        path_lower = Path(path).as_posix().lower()
        title_lower = title.lower()
        if (
            identifier_lower == path_lower
            or identifier_lower in path_lower
            or Path(path_lower).name == Path(identifier_lower).name
            or identifier_lower == title_lower
            or identifier_lower in title_lower
        ):
            return f

    return None


def _extract_summary(text: str, max_chars: int = 600) -> str:
    """
    从文本中提取摘要
    
    使用现有 tokenize 给句子打分，选分最高的几句按原文顺序拼成摘要
    """
    from .text import tokenize
    
    # 分割句子（按中文句号、问号、感叹号、英文句号等）
    sentence_endings = r'[。！？.!?]\s*'
    
    # 使用正则分割，保留分隔符
    sentences = re.split(f'({sentence_endings})', text)
    
    # 重组句子（分割符和前面的句子合并）
    processed_sentences = []
    for i in range(0, len(sentences) - 1, 2):
        if i + 1 < len(sentences):
            full_sentence = sentences[i] + sentences[i + 1]
            if full_sentence.strip():
                processed_sentences.append(full_sentence.strip())
    
    # 如果没有分割成功，直接返回原文本
    if not processed_sentences:
        # 按段落分割
        paragraphs = text.split('\n\n')
        if paragraphs and len(text) > max_chars:
            # 取前几个段落
            result = ""
            for para in paragraphs:
                if len(result) + len(para) < max_chars:
                    result += para + "\n\n"
                else:
                    break
            return result.strip()
        return text[:max_chars]
    
    # 为每个句子打分
    scored_sentences = []
    for sentence in processed_sentences:
        # 分词
        tokens = tokenize(sentence)
        
        # 评分规则：
        # 1. 长度适中（10-100字符为佳）
        # 2. 包含关键词（句子长度加权）
        # 3. 标题特征（包含#、：等）
        score = 0
        
        # 长度得分：10-100字符最佳
        char_count = len(sentence)
        if 10 <= char_count <= 100:
            score += 10
        elif 0 < char_count < 10:
            score += char_count
        elif char_count > 100:
            score += 100 / char_count * 10
        
        # 关键词密度得分
        if tokens:
            unique_tokens = len(set(tokens))
            score += unique_tokens * 0.5
        
        # 标题特征
        if '#' in sentence or '：' in sentence or ':' in sentence:
            score += 5
        
        # 包含数字、日期等
        if re.search(r'\d', sentence):
            score += 3
        
        # 句子长度加分（但不超过100字符）
        score += min(char_count / 20, 5)
        
        scored_sentences.append((sentence, score))
    
    # 按得分排序，选得分最高的句子
    scored_sentences.sort(key=lambda x: x[1], reverse=True)
    
    # 选择足够多的句子达到 max_chars
    selected_sentences = []
    total_chars = 0
    
    # 保留原始顺序
    sentence_to_score = {s: score for s, score in scored_sentences}
    
    # 按原始顺序选择得分高的句子
    for sentence in processed_sentences:
        if sentence in sentence_to_score and sentence_to_score[sentence] > 0:
            if total_chars + len(sentence) <= max_chars:
                selected_sentences.append(sentence)
                total_chars += len(sentence)
            elif len(selected_sentences) < 2 and len(sentence) > 0:
                # 如果还没有选到句子，截断第一个长句
                truncated = sentence[:max_chars]
                # 尝试在空格或标点处截断
                for sep in ['，', ',', '、', ' ']:
                    pos = truncated.rfind(sep)
                    if pos > max_chars * 0.7:
                        truncated = truncated[:pos]
                        break
                selected_sentences.append(truncated + "...")
                break
    
    # 如果选中的句子太少，取前几句
    if len(selected_sentences) < 2:
        result = ""
        for sentence in processed_sentences[:3]:
            if len(result) + len(sentence) < max_chars:
                result += sentence
            else:
                break
        if result:
            return result.strip()
        else:
            return text[:max_chars]
    
    return " ".join(selected_sentences)
