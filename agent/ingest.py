import os
import hashlib
import zipfile
from pathlib import Path
from typing import Dict, List, Set
from datetime import datetime
from xml.etree import ElementTree

from .text import chunk_text
from .embeddings import embed_text
from .storage import Storage


def ingest(settings: Dict) -> Dict:
    """
    摄入文档到向量数据库
    
    Args:
        settings: 配置字典，包含 notes_dir, db_path 等
        
    Returns:
        统计信息: {added, updated, skipped, pruned}
    """
    notes_dir = settings.get('notes_dir', 'notes/')
    db_path = settings.get('db_path', 'data/agent.db')
    
    storage = Storage(db_path)
    
    # 支持的扩展名
    extensions = {'.md', '.markdown', '.txt', '.docx'}
    
    # 扫描文件
    current_files = set()
    stats = {'added': 0, 'updated': 0, 'skipped': 0, 'pruned': 0}
    
    # 递归扫描目录
    notes_path = Path(notes_dir)
    if not notes_path.exists():
        notes_path.mkdir(parents=True, exist_ok=True)
    
    for file_path in notes_path.rglob('*'):
        if file_path.is_file() and file_path.suffix.lower() in extensions:
            current_files.add(str(file_path))
            
            # 处理文件
            result = _process_file(file_path, storage, settings)
            if result == 'added':
                stats['added'] += 1
            elif result == 'updated':
                stats['updated'] += 1
            else:  # skipped
                stats['skipped'] += 1
    
    # 清理已删除的文件
    db_files = set(storage.list_all_paths())
    to_prune = db_files - current_files
    for path in to_prune:
        storage.delete_file(path)
        stats['pruned'] += 1
    
    return stats


def _process_file(file_path: Path, storage: Storage, settings: Dict) -> str:
    """处理单个文件，返回 'added', 'updated', 或 'skipped'"""
    # 读取文件（docx 走 zip+XML，其余按文本编码读取）
    try:
        content = _read_file_text(file_path)
    except Exception as e:
        print(f"读取文件失败 {file_path}: {e}")
        return 'skipped'
    
    # 计算文件hash
    file_hash = hashlib.sha256(content.encode('utf-8')).hexdigest()
    
    # 获取文件元数据
    stat = file_path.stat()
    mtime = stat.st_mtime
    size = stat.st_size
    
    # 检查是否已存在
    existing = storage.file_by_path(str(file_path))
    if existing and existing['file_hash'] == file_hash:
        return 'skipped'
    
    # 分块并生成向量
    chunks = chunk_text(content, max_chars=600, overlap=80)
    
    chunks_data = []
    for chunk in chunks:
        # 提取标题（如果是markdown）
        heading = _extract_heading(chunk)
        
        # 生成向量（默认本地，配置 API 后自动切换）
        embedding = embed_text(chunk, settings)
        
        chunks_data.append({
            'text': chunk,
            'heading': heading,
            'embedding': embedding
        })
    
    # 写入数据库
    file_id = storage.upsert_file(
        path=str(file_path),
        title=file_path.stem,
        mtime=mtime,
        size=size,
        file_hash=file_hash
    )
    
    storage.replace_file_chunks(file_id, chunks_data)
    
    return 'updated' if existing else 'added'


def _read_file_text(file_path: Path) -> str:
    """按文件类型读取文本。"""
    if file_path.suffix.lower() == '.docx':
        return _read_docx(file_path)
    return _read_text_file(file_path)


def _read_text_file(file_path: Path) -> str:
    raw = file_path.read_bytes()
    for encoding in ('utf-8', 'gb18030', 'latin-1'):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode('utf-8', errors='replace')


def _read_docx(file_path: Path) -> str:
    """从 .docx 的 word/document.xml 中提取所有段落文本。"""
    with zipfile.ZipFile(file_path) as archive:
        try:
            xml_data = archive.read('word/document.xml')
        except KeyError as exc:
            raise ValueError(f'不是有效的 docx 文件: {file_path}') from exc

    root = ElementTree.fromstring(xml_data)
    ns = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
    paragraphs = []
    for para in root.iter(f'{{{ns}}}p'):
        texts = [node.text or '' for node in para.iter(f'{{{ns}}}t')]
        line = ''.join(texts).strip()
        if line:
            paragraphs.append(line)
    return '\n'.join(paragraphs)


def _extract_heading(text: str) -> str:
    """从文本中提取标题（markdown第一行或前几个词）"""
    lines = text.strip().split('\n')
    if not lines:
        return ''
    
    first_line = lines[0].strip()
    # 如果是markdown标题
    if first_line.startswith('#'):
        # 移除 # 和空格
        heading = first_line.lstrip('#').strip()
        return heading
    
    # 否则取前50个字符
    return first_line[:50]
