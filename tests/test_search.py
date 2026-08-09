import pytest
import tempfile
import os
from pathlib import Path
from agent.ingest import ingest
from agent.search import search_notes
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
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    return file_path


def test_search_vector_similarity(test_env):
    """测试向量检索：搜索向量相关的内容"""
    notes_dir = test_env['notes_dir']
    
    # 创建测试笔记
    create_note(notes_dir, 'a.md', '''# 机器学习笔记
向量检索是一种重要的技术。在机器学习中，我们经常需要将文本分块，然后进行向量化处理。
分块策略会影响检索效果。''')
    
    create_note(notes_dir, 'b.md', '''# 番茄炒蛋菜谱
番茄炒蛋是一道经典的家常菜。
需要的食材：番茄、鸡蛋、盐、糖。''')
    
    create_note(notes_dir, 'c.md', '''# 读书笔记：人工智能
人工智能（AI）是计算机科学的一个重要分支。
本书讨论了机器学习、深度学习等技术。''')
    
    # 摄入
    ingest(test_env)
    
    # 搜索"向量检索"
    results = search_notes("向量检索", test_env, top_k=3)
    
    # 验证结果
    assert len(results) > 0
    # a.md 应该排在前面（包含"向量检索"和"分块"）
    assert results[0]['path'].endswith('a.md')
    assert results[0]['score'] > 0
    
    # 验证字段存在
    for result in results:
        assert 'path' in result
        assert 'title' in result
        assert 'heading' in result
        assert 'snippet' in result
        assert 'score' in result
        assert result['score'] > 0


def test_search_keyword_exact_match(test_env):
    """测试关键词精确匹配"""
    notes_dir = test_env['notes_dir']
    
    create_note(notes_dir, 'a.md', '# 机器学习\n向量检索和分块技术。')
    create_note(notes_dir, 'b.md', '# 番茄炒蛋\n番茄炒蛋需要番茄和鸡蛋。')
    create_note(notes_dir, 'c.md', '# 读书笔记\n关于人工智能的思考。')
    
    ingest(test_env)
    
    # 搜索"番茄"
    results = search_notes("番茄", test_env, top_k=3)
    
    # b.md 应该排第一
    assert len(results) > 0
    assert results[0]['path'].endswith('b.md')
    assert results[0]['score'] > 0
    
    # 检查片段中包含查询词
    assert '番茄' in results[0]['snippet']


def test_search_no_results(test_env):
    """测试搜索不存在的词返回空列表"""
    notes_dir = test_env['notes_dir']
    
    create_note(notes_dir, 'test.md', '# 测试\n这是一个测试文件。')
    
    ingest(test_env)
    
    # 搜索不存在的词
    results = search_notes("不存在的词", test_env, top_k=5)
    
    # 应该返回空列表
    assert results == []


def test_search_fields_present(test_env):
    """测试结果包含所有必需字段"""
    notes_dir = test_env['notes_dir']
    
    create_note(notes_dir, 'test.md', '# 测试标题\n这是测试内容。')
    
    ingest(test_env)
    
    results = search_notes("测试", test_env, top_k=1)
    
    assert len(results) == 1
    result = results[0]
    
    # 验证所有字段都存在
    assert 'path' in result
    assert 'title' in result
    assert 'heading' in result
    assert 'snippet' in result
    assert 'score' in result
    
    # 验证字段类型
    assert isinstance(result['path'], str)
    assert isinstance(result['title'], str)
    assert isinstance(result['heading'], str)
    assert isinstance(result['snippet'], str)
    assert isinstance(result['score'], float)
    
    # score 应该在 0-1 之间
    assert 0 <= result['score'] <= 1


def test_search_mixed_keywords(test_env):
    """测试混合关键词搜索"""
    notes_dir = test_env['notes_dir']
    
    create_note(notes_dir, 'a.md', '# 机器学习\n向量检索和分块。')
    create_note(notes_dir, 'b.md', '# 人工智能\n深度学习和神经网络。')
    create_note(notes_dir, 'c.md', '# 数据科学\n机器学习和数据分析。')
    
    ingest(test_env)
    
    # 搜索"机器学习 人工智能"
    results = search_notes("机器学习 人工智能", test_env, top_k=3)
    
    # 应该能找到相关结果
    assert len(results) > 0
    # 所有结果的分数应该大于0
    for result in results:
        assert result['score'] > 0


def test_search_snippet_cleanup(test_env):
    """测试摘要清理（换行替换为空格）"""
    notes_dir = test_env['notes_dir']
    
    content = """# 多行内容

这是第一行。
这是第二行。
这是第三行，内容很长，需要被截断成摘要。"""
    
    create_note(notes_dir, 'test.md', content)
    
    ingest(test_env)
    
    results = search_notes("内容", test_env, top_k=1)
    
    assert len(results) == 1
    snippet = results[0]['snippet']
    
    # 应该没有换行符
    assert '\n' not in snippet
    assert '\r' not in snippet


def test_search_alpha_parameter(test_env):
    """测试alpha参数影响搜索结果"""
    notes_dir = test_env['notes_dir']
    
    # 创建混合内容
    create_note(notes_dir, 'a.md', '# 机器学习\n向量检索技术非常有用。')
    create_note(notes_dir, 'b.md', '# 检索技术\n向量检索是信息检索的重要方法。')
    
    ingest(test_env)
    
    # 使用不同的alpha值搜索
    results_high_alpha = search_notes("向量检索", test_env, alpha=0.9, top_k=2)
    results_low_alpha = search_notes("向量检索", test_env, alpha=0.1, top_k=2)
    
    # 两个结果应该都有内容
    assert len(results_high_alpha) > 0
    assert len(results_low_alpha) > 0
    
    # 不同alpha可能导致不同排序
    # 但这里主要测试参数不会导致崩溃


def test_search_empty_query(test_env):
    """测试空查询"""
    notes_dir = test_env['notes_dir']
    
    create_note(notes_dir, 'test.md', '# 测试\n内容')
    
    ingest(test_env)
    
    # 空查询应该返回空结果
    results = search_notes("", test_env)
    assert results == []


def test_search_stop_words(test_env):
    """测试停用词处理"""
    notes_dir = test_env['notes_dir']
    
    create_note(notes_dir, 'test.md', '# 测试\n机器学习技术。')
    
    ingest(test_env)
    
    # 搜索包含常见词
    results = search_notes("的", test_env)
    # 可能返回空或相关结果
    assert isinstance(results, list)