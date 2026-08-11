import pytest
import tempfile
import os
import shutil
from pathlib import Path
import json

from agent.ingest import ingest
from agent.storage import Storage
from agent.tools import execute_tool
from agent.text import tokenize


@pytest.fixture
def test_env():
    """创建测试环境"""
    with tempfile.TemporaryDirectory() as notes_dir:
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as db_file:
            db_path = db_file.name
        
        # 创建 .agent_data 目录
        data_dir = Path(notes_dir) / '.agent_data'
        data_dir.mkdir(exist_ok=True)
        
        settings = {
            'notes_dir': notes_dir,
            'db_path': db_path,
            'data_dir': str(data_dir)
        }
        
        # 创建测试笔记
        create_note(notes_dir, 'test.md', '''# 测试文档
这是测试文档的第一段内容。
包含一些重要的信息。
第二段内容也很重要。
第三段是额外的内容。''')
        
        create_note(notes_dir, 'archive.md', '''# 归档测试
这个文档将被归档。
包含一些测试数据。''')
        
        create_note(notes_dir, 'long.md', '''# 长文档
这是第一段，介绍背景信息。
这是第二段，讲述主要内容。
这是第三段，深入讨论细节。
这是第四段，提供示例说明。
这是第五段，总结全文要点。
这是第六段，补充额外信息。
这是第七段，展望未来方向。
这是第八段，给出最终结论。''')
        
        # 摄入
        ingest(settings)
        
        yield settings
        
        # 清理
        if os.path.exists(db_path):
            os.unlink(db_path)


def create_note(notes_dir: str, filename: str, content: str):
    """创建测试笔记文件"""
    file_path = Path(notes_dir) / filename
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    return file_path


def test_archive_dry_run(test_env):
    """测试归档的 dry-run 模式"""
    settings = test_env
    notes_dir = Path(settings['notes_dir'])
    
    # 确认文件存在
    source_file = notes_dir / 'archive.md'
    assert source_file.exists()
    
    # 执行 dry-run 归档
    result = execute_tool(
        'archive_document',
        {
            'identifier': 'archive.md',
            'destination': 'archive',
            'apply': False
        },
        settings
    )
    
    # 验证输出包含预览信息
    assert '预览' in result
    assert '归档计划' in result
    assert 'archive.md' in result
    
    # 验证原文件还在
    assert source_file.exists()
    
    # 验证 archive 目录不存在（或为空）
    archive_dir = notes_dir / 'archive'
    if archive_dir.exists():
        assert not any(archive_dir.iterdir())
    
    # 验证没有写 actions 日志
    storage = Storage(settings['db_path'])
    actions = storage.list_actions(limit=10)
    archive_actions = [a for a in actions if a['kind'] == 'archive']
    assert len(archive_actions) == 0


def test_archive_apply(test_env):
    """测试实际归档操作"""
    settings = test_env
    notes_dir = Path(settings['notes_dir'])
    
    # 确认文件存在
    source_file = notes_dir / 'archive.md'
    assert source_file.exists()
    
    # 执行归档
    result = execute_tool(
        'archive_document',
        {
            'identifier': 'archive.md',
            'destination': 'archive',
            'apply': True
        },
        settings
    )
    
    # 验证输出
    assert '归档成功' in result
    assert 'archive.md' in result
    
    # 验证原文件已移动
    assert not source_file.exists()
    
    # 验证目标文件存在
    dest_file = notes_dir / 'archive' / 'archive.md'
    assert dest_file.exists()
    
    # 验证数据库更新
    storage = Storage(settings['db_path'])
    file_info = storage.file_by_path(str(dest_file))
    assert file_info is not None
    assert file_info['title'] == 'archive'
    
    # 验证 actions 日志
    actions = storage.list_actions(limit=10)
    archive_actions = [a for a in actions if a['kind'] == 'archive']
    assert len(archive_actions) == 1
    
    # 验证 undo_payload 包含旧路径
    action = archive_actions[0]
    assert 'undo_payload' in action
    assert action['undo_payload']['old_path'] == str(source_file)
    assert action['undo_payload']['new_path'] == str(dest_file)


def test_archive_duplicate_filename(test_env):
    """测试目标文件已存在时自动加序号"""
    settings = test_env
    notes_dir = Path(settings['notes_dir'])
    
    # 创建两个文件
    create_note(notes_dir, 'dup1.md', '# 重复文件1\n内容1')
    create_note(notes_dir, 'dup2.md', '# 重复文件2\n内容2')
    
    # 重新摄入
    ingest(settings)
    
    # 第一次归档
    result1 = execute_tool(
        'archive_document',
        {
            'identifier': 'dup1.md',
            'destination': 'archive',
            'apply': True
        },
        settings
    )
    assert '归档成功' in result1
    
    # 第一次归档的目标文件
    dest_file1 = notes_dir / 'archive' / 'dup1.md'
    assert dest_file1.exists()
    
    # 制造同名冲突：先在 archive 里放一个 dup2.md
    archive_dir = notes_dir / 'archive'
    archive_dir.mkdir(exist_ok=True)
    (archive_dir / 'dup2.md').write_text('已存在的同名文件', encoding='utf-8')

    # 第二次归档（目标已存在，应自动加序号）
    result2 = execute_tool(
        'archive_document',
        {
            'identifier': 'dup2.md',
            'destination': 'archive',
            'apply': True
        },
        settings
    )
    assert '归档成功' in result2
    
    # 验证旧文件未被覆盖，新文件加了序号
    dest_file2 = archive_dir / 'dup2_1.md'
    assert dest_file2.exists()
    assert (archive_dir / 'dup2.md').read_text(encoding='utf-8') == '已存在的同名文件'
    
    # 验证第一个文件没有被覆盖
    assert dest_file1.exists()
    assert dest_file1.read_text(encoding='utf-8') == '# 重复文件1\n内容1'


def test_archive_security_check(test_env):
    """测试归档安全校验：目标路径必须在 archive 目录内"""
    settings = test_env
    notes_dir = Path(settings['notes_dir'])
    
    # 创建一个测试文件
    create_note(notes_dir, 'security.md', '# 安全测试\n内容')
    ingest(settings)
    
    # 尝试归档到非法路径（应该被阻止）
    result = execute_tool(
        'archive_document',
        {
            'identifier': 'security.md',
            'destination': '../outside',  # 试图逃逸到外面
            'apply': True
        },
        settings
    )
    
    # 应该返回错误信息
    assert '目标路径不在 archive 目录内' in result or '不在笔记目录内' in result
    
    # 原文件应该还在
    source_file = notes_dir / 'security.md'
    assert source_file.exists()


def test_summarize_preview(test_env):
    """测试摘要预览模式"""
    settings = test_env
    notes_dir = Path(settings['notes_dir'])
    
    # 执行摘要预览
    result = execute_tool(
        'summarize_document',
        {
            'identifier': 'long.md',
            'max_chars': 600,
            'write': False
        },
        settings
    )
    
    # 验证输出包含摘要
    assert '摘要' in result
    assert '主要' in result or '内容' in result
    assert len(result) > 100
    
    # 验证没有生成摘要文件
    summaries_dir = Path(settings['data_dir']) / 'summaries'
    if summaries_dir.exists():
        summary_files = list(summaries_dir.glob('*.summary.md'))
        # 应该没有新文件（可能之前不存在）
        assert len(summary_files) == 0
    
    # 验证没有写 actions 日志
    storage = Storage(settings['db_path'])
    actions = storage.list_actions(limit=10)
    summarize_actions = [a for a in actions if a['kind'] == 'summarize']
    assert len(summarize_actions) == 0


def test_summarize_write(test_env):
    """测试摘要写入文件"""
    settings = test_env
    notes_dir = Path(settings['notes_dir'])
    
    # 执行摘要并写入文件
    result = execute_tool(
        'summarize_document',
        {
            'identifier': 'long.md',
            'max_chars': 600,
            'write': True
        },
        settings
    )
    
    # 验证输出包含保存信息
    assert '摘要已保存' in result
    assert 'long.md' in result
    assert '.summary.md' in result
    
    # 验证摘要文件生成
    summaries_dir = Path(settings['data_dir']) / 'summaries'
    assert summaries_dir.exists()
    
    summary_files = list(summaries_dir.glob('*.summary.md'))
    assert len(summary_files) >= 1
    
    # 验证摘要内容
    summary_file = summary_files[0]
    content = summary_file.read_text(encoding='utf-8')
    assert '# 摘要' in content
    assert 'long' in content
    assert len(content) > 100
    
    # 验证 actions 日志
    storage = Storage(settings['db_path'])
    actions = storage.list_actions(limit=10)
    summarize_actions = [a for a in actions if a['kind'] == 'summarize']
    assert len(summarize_actions) == 1
    
    # 验证 payload
    action = summarize_actions[0]
    assert 'payload' in action
    assert action['payload']['path'] == str(notes_dir / 'long.md')
    assert 'summary_path' in action['payload']
    assert action['payload']['summary_length'] > 0
    
    # 验证 undo_payload
    assert 'undo_payload' in action
    assert action['undo_payload']['action'] == 'remove_summary'
    assert 'summary_path' in action['undo_payload']


def test_summarize_contains_key_sentences(test_env):
    """测试摘要包含关键句子"""
    settings = test_env
    notes_dir = Path(settings['notes_dir'])
    
    # 创建包含明确关键句的文档
    content = """# 关键句测试
    
    这是第一句，介绍背景。
    这是第二句，讲述核心观点。
    这是第三句，提供例证。
    这是第四句，总结全文。
    这是第五句，展望未来。"""
    
    create_note(notes_dir, 'key.md', content)
    ingest(settings)
    
    # 生成摘要
    result = execute_tool(
        'summarize_document',
        {
            'identifier': 'key.md',
            'max_chars': 200,
            'write': False
        },
        settings
    )
    
    # 验证摘要包含关键句
    # 应该包含"核心观点"或"总结"等关键词
    assert '核心' in result or '总结' in result or '观点' in result
    assert len(result) > 50


def test_summarize_multiple_files(test_env):
    """测试多个文件摘要（写入模式）"""
    settings = test_env
    notes_dir = Path(settings['notes_dir'])
    
    # 创建多个文件
    for i in range(3):
        create_note(notes_dir, f'multi_{i}.md', f'# 文件{i}\n这是文件{i}的内容。' * 10)
    
    ingest(settings)
    
    summaries_dir = Path(settings['data_dir']) / 'summaries'
    
    # 为每个文件生成摘要
    for i in range(3):
        result = execute_tool(
            'summarize_document',
            {
                'identifier': f'multi_{i}.md',
                'max_chars': 300,
                'write': True
            },
            settings
        )
        assert '摘要已保存' in result
    
    # 验证所有摘要文件都存在
    summary_files = list(summaries_dir.glob('multi_*.summary.md'))
    assert len(summary_files) == 3
    
    # 验证 actions 日志有3条
    storage = Storage(settings['db_path'])
    actions = storage.list_actions(limit=20)
    summarize_actions = [a for a in actions if a['kind'] == 'summarize']
    assert len(summarize_actions) == 3


def test_summarize_empty_document(test_env):
    """测试空文档摘要"""
    settings = test_env
    notes_dir = Path(settings['notes_dir'])
    
    # 创建空文档
    create_note(notes_dir, 'empty.md', '')
    ingest(settings)
    
    # 生成摘要
    result = execute_tool(
        'summarize_document',
        {
            'identifier': 'empty.md',
            'max_chars': 600,
            'write': False
        },
        settings
    )
    
    # 应该返回空内容或提示
    assert '摘要' in result or '没有内容' in result


def test_archive_and_summarize_integration(test_env):
    """测试归档和摘要的集成流程"""
    settings = test_env
    notes_dir = Path(settings['notes_dir'])
    
    # 创建文件
    create_note(notes_dir, 'integrate.md', '# 集成测试\n这是集成测试的内容。')
    ingest(settings)
    
    source_file = notes_dir / 'integrate.md'
    
    # 1. 先生成摘要
    result1 = execute_tool(
        'summarize_document',
        {
            'identifier': 'integrate.md',
            'max_chars': 200,
            'write': True
        },
        settings
    )
    assert '摘要已保存' in result1
    
    # 验证摘要文件存在
    summaries_dir = Path(settings['data_dir']) / 'summaries'
    summary_files = list(summaries_dir.glob('integrate*.summary.md'))
    assert len(summary_files) == 1
    
    # 2. 再归档文件
    result2 = execute_tool(
        'archive_document',
        {
            'identifier': 'integrate.md',
            'destination': 'archive',
            'apply': True
        },
        settings
    )
    assert '归档成功' in result2
    
    # 验证原文件已移动
    assert not source_file.exists()
    assert (notes_dir / 'archive' / 'integrate.md').exists()
    
    # 3. 验证 actions 日志包含两种操作
    storage = Storage(settings['db_path'])
    actions = storage.list_actions(limit=20)
    
    archive_actions = [a for a in actions if a['kind'] == 'archive']
    summarize_actions = [a for a in actions if a['kind'] == 'summarize']
    
    assert len(archive_actions) >= 1
    assert len(summarize_actions) >= 1
    
    # 4. 验证摘要文件的 undo_payload
    summary_action = summarize_actions[0]
    assert summary_action['undo_payload']['action'] == 'remove_summary'
    assert '.summary.md' in summary_action['undo_payload']['summary_path']


def test_archive_dry_run_no_log(test_env):
    """验证 dry-run 不会写入日志"""
    settings = test_env
    notes_dir = Path(settings['notes_dir'])
    
    # 执行多次 dry-run
    for i in range(3):
        execute_tool(
            'archive_document',
            {
                'identifier': 'test.md',
                'destination': 'archive',
                'apply': False
            },
            settings
        )
    
    # 验证没有 archive 日志
    storage = Storage(settings['db_path'])
    actions = storage.list_actions(limit=20)
    archive_actions = [a for a in actions if a['kind'] == 'archive']
    assert len(archive_actions) == 0


def test_summarize_preview_no_log(test_env):
    """验证摘要预览不会写入日志"""
    settings = test_env
    notes_dir = Path(settings['notes_dir'])
    
    # 执行多次预览
    for i in range(3):
        execute_tool(
            'summarize_document',
            {
                'identifier': 'test.md',
                'max_chars': 200,
                'write': False
            },
            settings
        )
    
    # 验证没有 summarize 日志
    storage = Storage(settings['db_path'])
    actions = storage.list_actions(limit=20)
    summarize_actions = [a for a in actions if a['kind'] == 'summarize']
    assert len(summarize_actions) == 0
