import os
import tempfile
from pathlib import Path

import pytest

from agent.agent import run_agent
from agent.ingest import ingest


@pytest.fixture
def test_env():
    with tempfile.TemporaryDirectory() as notes_dir:
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as db_file:
            db_path = db_file.name

        settings = {
            'notes_dir': notes_dir,
            'db_path': db_path
        }

        yield settings

        if os.path.exists(db_path):
            os.unlink(db_path)


def create_note(notes_dir: str, filename: str, content: str):
    file_path = Path(notes_dir) / filename
    file_path.write_text(content, encoding='utf-8')
    return file_path


def test_ask_about_memory(test_env):
    create_note(test_env['notes_dir'], 'note.md', '# 用户记忆\n关于用户记忆和知识库的记录。')
    ingest(test_env)

    answer, _ = run_agent('我之前记过关于记忆的内容吗', test_env)

    assert 'note.md' in answer
    assert '记忆' in answer


def test_ask_list_documents(test_env):
    create_note(test_env['notes_dir'], 'a.md', '内容A')
    create_note(test_env['notes_dir'], 'b.md', '内容B')
    ingest(test_env)

    answer, _ = run_agent('列出所有文档', test_env)

    assert 'a.md' in answer
    assert 'b.md' in answer


def test_ask_read_document(test_env):
    create_note(test_env['notes_dir'], 'note.md', '# 标题\n正文内容。')
    ingest(test_env)

    answer, _ = run_agent('帮我读一下 note.md', test_env)

    assert '正文内容' in answer


def test_history_bounded(test_env):
    create_note(test_env['notes_dir'], 'note.md', '内容')
    ingest(test_env)

    history = []
    for _ in range(30):
        _, history = run_agent('我之前记过关于记忆的内容吗', test_env, history)

    assert len(history) <= 20


def test_empty_input(test_env):
    answer, history = run_agent('   ', test_env)

    assert '有效的问题' in answer
    assert history == []
