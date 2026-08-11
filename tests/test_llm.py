import json

import pytest

from agent.agent import run_agent
from agent.embeddings import embed_text
from agent.ingest import ingest
from agent.llm import run_llm_agent


class FakeResponse:
    def __init__(self, payload):
        self._data = json.dumps(payload).encode('utf-8')

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return self._data


def make_settings(tmp_path, with_key=True):
    notes_dir = tmp_path / 'notes'
    notes_dir.mkdir()
    (notes_dir / 'note.md').write_text('# 用户记忆\n关于用户记忆和知识库的记录。', encoding='utf-8')

    settings = {
        'notes_dir': str(notes_dir),
        'db_path': str(tmp_path / 'index.db'),
        'data_dir': str(tmp_path / '.agent_data'),
        'embedding_provider': 'local',
    }
    if with_key:
        settings.update({
            'openai_api_key': 'sk-test-only',
            'openai_base_url': 'https://api.fake.local/v1',
            'chat_model': 'gpt-4o-mini',
        })

    ingest(settings)
    return settings


def test_openai_embedding_provider(monkeypatch):
    def fake_urlopen(request, timeout=None):
        assert request.full_url.endswith('/embeddings')
        return FakeResponse({'data': [{'embedding': [0.1, 0.2, 0.3]}]})

    monkeypatch.setattr('agent.embeddings.urlopen', fake_urlopen)
    result = embed_text('机器学习', {
        'embedding_provider': 'openai',
        'openai_api_key': 'sk-test-only',
    })
    assert result == [0.1, 0.2, 0.3]


def test_llm_agent_calls_tool(tmp_path, monkeypatch):
    settings = make_settings(tmp_path)
    calls = []

    def fake_urlopen(request, timeout=None):
        calls.append(request)
        body = json.loads(request.data.decode('utf-8'))
        if len(calls) == 1:
            message = {
                'role': 'assistant',
                'content': None,
                'tool_calls': [{
                    'id': 'call_1',
                    'type': 'function',
                    'function': {'name': 'search_notes', 'arguments': '{"query": "记忆"}'},
                }],
            }
        else:
            message = {'role': 'assistant', 'content': '找到了相关内容。'}
        return FakeResponse({'choices': [{'message': message}]})

    monkeypatch.setattr('agent.llm.urlopen', fake_urlopen)

    answer, history = run_llm_agent('我之前记过关于记忆的内容吗', settings)

    assert answer == '找到了相关内容。'
    assert len(history) == 2
    assert len(calls) == 2


def test_run_agent_uses_llm_when_key_present(tmp_path, monkeypatch):
    settings = make_settings(tmp_path)

    def fake_chat_completion(messages, settings, tools=None):
        return {'role': 'assistant', 'content': 'LLM 回答'}

    monkeypatch.setattr('agent.llm.chat_completion', fake_chat_completion)

    answer, _ = run_agent('随便问什么', settings)
    assert answer == 'LLM 回答'


def test_run_agent_falls_back_to_local(tmp_path, monkeypatch):
    settings = make_settings(tmp_path)

    def fake_chat_completion(messages, settings, tools=None):
        raise RuntimeError('network down')

    monkeypatch.setattr('agent.llm.chat_completion', fake_chat_completion)

    answer, _ = run_agent('我之前记过关于记忆的内容吗', settings)
    assert 'note.md' in answer


def test_llm_history_bounded(tmp_path, monkeypatch):
    settings = make_settings(tmp_path)

    def fake_chat_completion(messages, settings, tools=None):
        return {'role': 'assistant', 'content': '回答'}

    monkeypatch.setattr('agent.llm.chat_completion', fake_chat_completion)

    history = []
    for _ in range(30):
        _, history = run_llm_agent('问题', settings, history)

    assert len(history) <= 20
