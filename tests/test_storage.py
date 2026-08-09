import pytest
import tempfile
import os
import json
from pathlib import Path
from agent.storage import Storage


@pytest.fixture
def temp_db():
    """创建临时数据库"""
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
        db_path = f.name
    
    yield db_path
    
    # 清理
    if os.path.exists(db_path):
        os.unlink(db_path)


@pytest.fixture
def storage(temp_db):
    return Storage(temp_db)


def test_storage_init(storage):
    """测试数据库初始化"""
    # 验证表存在
    with storage._get_connection() as conn:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        table_names = {t[0] for t in tables}
        assert 'files' in table_names
        assert 'chunks' in table_names
        assert 'embeddings' in table_names


def test_upsert_file(storage):
    """测试文件插入和更新"""
    # 插入新文件
    file_id = storage.upsert_file(
        path="/test/file.md",
        title="Test File",
        mtime=1234567890.0,
        size=1024,
        file_hash="abc123"
    )
    assert file_id > 0
    
    # 验证插入
    file_info = storage.file_by_path("/test/file.md")
    assert file_info is not None
    assert file_info['title'] == "Test File"
    assert file_info['file_hash'] == "abc123"
    
    # 更新文件
    file_id2 = storage.upsert_file(
        path="/test/file.md",
        title="Updated File",
        mtime=1234567899.0,
        size=2048,
        file_hash="def456"
    )
    assert file_id2 == file_id
    
    # 验证更新
    file_info2 = storage.file_by_path("/test/file.md")
    assert file_info2['title'] == "Updated File"
    assert file_info2['file_hash'] == "def456"


def test_replace_file_chunks(storage):
    """测试替换文件分块"""
    # 插入文件
    file_id = storage.upsert_file("/test/file.md", "Test")
    
    # 插入分块
    chunks = [
        {'text': '第一段', 'heading': '标题1', 'embedding': [0.1, 0.2, 0.3]},
        {'text': '第二段', 'heading': '标题2', 'embedding': [0.4, 0.5, 0.6]},
    ]
    storage.replace_file_chunks(file_id, chunks)
    
    # 验证
    retrieved = storage.get_file_chunks(file_id)
    assert len(retrieved) == 2
    assert retrieved[0]['text'] == '第一段'
    assert retrieved[0]['heading'] == '标题1'
    assert retrieved[0]['embedding'] == [0.1, 0.2, 0.3]
    
    # 替换为新分块
    new_chunks = [
        {'text': '新段落', 'heading': '新标题', 'embedding': [0.7, 0.8, 0.9]},
    ]
    storage.replace_file_chunks(file_id, new_chunks)
    
    retrieved2 = storage.get_file_chunks(file_id)
    assert len(retrieved2) == 1
    assert retrieved2[0]['text'] == '新段落'


def test_list_files(storage):
    """测试列出文件"""
    # 插入多个文件
    for i in range(5):
        storage.upsert_file(f"/test/file{i}.md", f"File{i}")
    
    files = storage.list_files(limit=3)
    assert len(files) == 3
    
    # 按索引时间降序
    files_all = storage.list_files(limit=10)
    assert len(files_all) == 5


def test_counts(storage):
    """测试计数功能"""
    # 插入文件
    file_id = storage.upsert_file("/test/file.md", "Test")
    
    # 插入分块
    chunks = [
        {'text': '段落1', 'heading': '', 'embedding': [0.1, 0.2]},
        {'text': '段落2', 'heading': '', 'embedding': [0.3, 0.4]},
        {'text': '段落3', 'heading': '', 'embedding': [0.5, 0.6]},
    ]
    storage.replace_file_chunks(file_id, chunks)
    
    file_count, chunk_count = storage.counts()
    assert file_count == 1
    assert chunk_count == 3


def test_delete_file(storage):
    """测试删除文件（级联删除）"""
    # 插入文件和分块
    file_id = storage.upsert_file("/test/file.md", "Test")
    chunks = [
        {'text': '段落', 'heading': '', 'embedding': [0.1, 0.2]},
    ]
    storage.replace_file_chunks(file_id, chunks)
    
    # 验证存在
    assert storage.file_by_path("/test/file.md") is not None
    
    # 删除
    assert storage.delete_file("/test/file.md") == True
    
    # 验证已删除（级联删除）
    assert storage.file_by_path("/test/file.md") is None
    file_count, chunk_count = storage.counts()
    assert file_count == 0
    assert chunk_count == 0
    
    # 删除不存在的文件
    assert storage.delete_file("/test/nonexist.md") == False


def test_foreign_key_cascade(storage):
    """测试外键级联删除"""
    # 插入文件和分块
    file_id = storage.upsert_file("/test/file.md", "Test")
    chunks = [
        {'text': '段落1', 'heading': '', 'embedding': [0.1, 0.2]},
        {'text': '段落2', 'heading': '', 'embedding': [0.3, 0.4]},
    ]
    storage.replace_file_chunks(file_id, chunks)
    
    # 验证分块存在
    with storage._get_connection() as conn:
        chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        embed_count = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
        assert chunk_count == 2
        assert embed_count == 2
    
    # 删除文件（应该级联删除分块和embeddings）
    storage.delete_file("/test/file.md")
    
    with storage._get_connection() as conn:
        chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        embed_count = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
        assert chunk_count == 0
        assert embed_count == 0