import pytest
import tempfile
import os
import shutil
from pathlib import Path
from agent.ingest import ingest
from agent.storage import Storage


@pytest.fixture
def test_env():
    """创建测试环境"""
    with tempfile.TemporaryDirectory() as notes_dir:
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as db_file:
            db_path = db_file.name
        
        settings = {
            'notes_dir': notes_dir,
            'db_path': db_path
        }
        
        yield settings
        
        # 清理
        if os.path.exists(db_path):
            os.unlink(db_path)


def create_note(notes_dir: str, filename: str, content: str):
    """创建测试笔记文件"""
    file_path = Path(notes_dir) / filename
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    return file_path


def test_ingest_first_run(test_env):
    """测试首次摄入"""
    notes_dir = test_env['notes_dir']
    
    # 创建测试文件
    create_note(notes_dir, 'test1.md', '# 测试\n这是测试内容。')
    create_note(notes_dir, 'test2.txt', 'Hello world!')
    create_note(notes_dir, 'sub/test3.md', '# 子目录\n子目录内容。')
    
    # 执行摄入
    stats = ingest(test_env)
    
    # 验证统计
    assert stats['added'] == 3
    assert stats['updated'] == 0
    assert stats['skipped'] == 0
    assert stats['pruned'] == 0
    
    # 验证数据库
    storage = Storage(test_env['db_path'])
    file_count, chunk_count = storage.counts()
    assert file_count == 3
    # 每个文件至少1个分块
    assert chunk_count >= 3


def test_ingest_skip_unchanged(test_env):
    """测试再次摄入相同文件跳过"""
    notes_dir = test_env['notes_dir']
    
    # 创建文件
    create_note(notes_dir, 'test.md', '# 测试\n这是测试内容。')
    
    # 第一次摄入
    stats1 = ingest(test_env)
    assert stats1['added'] == 1
    
    # 第二次摄入（文件未变）
    stats2 = ingest(test_env)
    assert stats2['added'] == 0
    assert stats2['updated'] == 0
    assert stats2['skipped'] == 1
    assert stats2['pruned'] == 0
    
    # 数据库不变
    storage = Storage(test_env['db_path'])
    file_count, chunk_count = storage.counts()
    assert file_count == 1
    assert chunk_count >= 1


def test_ingest_update_changed(test_env):
    """测试文件修改后更新"""
    notes_dir = test_env['notes_dir']
    file_path = create_note(notes_dir, 'test.md', '# 原始\n原始内容。')
    
    # 第一次摄入
    stats1 = ingest(test_env)
    assert stats1['added'] == 1
    
    storage = Storage(test_env['db_path'])
    original_file = storage.file_by_path(str(file_path))
    original_chunks = storage.get_file_chunks(original_file['id'])
    
    # 修改文件
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write('# 更新\n更新后的内容。\n更多内容。')
    
    # 再次摄入
    stats2 = ingest(test_env)
    assert stats2['added'] == 0
    assert stats2['updated'] == 1
    assert stats2['skipped'] == 0
    assert stats2['pruned'] == 0
    
    # 验证数据库更新
    updated_file = storage.file_by_path(str(file_path))
    assert updated_file['id'] == original_file['id']
    assert updated_file['file_hash'] != original_file['file_hash']
    
    updated_chunks = storage.get_file_chunks(updated_file['id'])
    # 内容应该不同
    assert updated_chunks[0]['text'] != original_chunks[0]['text']


def test_ingest_prune_deleted(test_env):
    """测试删除文件后清理"""
    notes_dir = test_env['notes_dir']
    
    # 创建文件
    create_note(notes_dir, 'test1.md', '# 文件1\n内容1')
    create_note(notes_dir, 'test2.md', '# 文件2\n内容2')
    create_note(notes_dir, 'test3.md', '# 文件3\n内容3')
    
    # 第一次摄入
    stats1 = ingest(test_env)
    assert stats1['added'] == 3
    
    # 删除一个文件
    os.unlink(Path(notes_dir) / 'test2.md')
    
    # 再次摄入
    stats2 = ingest(test_env)
    assert stats2['added'] == 0
    assert stats2['updated'] == 0
    assert stats2['skipped'] == 2  # 剩余的两个
    assert stats2['pruned'] == 1   # 删除的一个
    
    # 验证数据库
    storage = Storage(test_env['db_path'])
    file_count, chunk_count = storage.counts()
    assert file_count == 2


def test_ingest_mixed_operations(test_env):
    """测试混合操作：新增+更新+跳过+删除"""
    notes_dir = test_env['notes_dir']
    
    # 初始文件
    create_note(notes_dir, 'keep.md', '保持不变')
    create_note(notes_dir, 'update.md', '原始内容')
    create_note(notes_dir, 'delete.md', '将被删除')
    
    # 第一次摄入
    stats1 = ingest(test_env)
    assert stats1['added'] == 3
    
    # 修改文件
    with open(Path(notes_dir) / 'update.md', 'w', encoding='utf-8') as f:
        f.write('新内容')
    
    # 新增文件
    create_note(notes_dir, 'new.md', '新文件')
    
    # 删除文件
    os.unlink(Path(notes_dir) / 'delete.md')
    
    # 再次摄入
    stats2 = ingest(test_env)
    assert stats2['added'] == 1      # new.md
    assert stats2['updated'] == 1    # update.md
    assert stats2['skipped'] == 1    # keep.md
    assert stats2['pruned'] == 1     # delete.md
    
    # 验证最终状态
    storage = Storage(test_env['db_path'])
    files = storage.list_files(limit=10)
    paths = {f['path'] for f in files}
    
    assert str(Path(notes_dir) / 'keep.md') in paths
    assert str(Path(notes_dir) / 'update.md') in paths
    assert str(Path(notes_dir) / 'new.md') in paths
    assert str(Path(notes_dir) / 'delete.md') not in paths