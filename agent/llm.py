import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .tools import TOOLS, execute_tool

MAX_HISTORY = 20
MAX_STEPS = 5
MAX_OUTPUT_LENGTH = 2000

SYSTEM_PROMPT = (
    '你是运行在本地的个人笔记助手。用户可以问你之前记过什么，'
    '也可以让你整理、归档、生成摘要。'
    '你需要通过工具获取真实信息，不要编造内容。'
    '回答简洁，引用文件路径。'
    '归档和写文件这类有副作用的操作，先向用户说明计划，默认不要执行。'
)


def chat_completion(messages: list, settings: dict, tools: list | None = None) -> dict:
    """调用 OpenAI 兼容的 /chat/completions 接口。"""
    api_key = settings.get('openai_api_key') or os.environ.get('OPENAI_API_KEY')
    if not api_key:
        raise RuntimeError('未设置 OPENAI_API_KEY')

    base_url = (
        settings.get('openai_base_url')
        or os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1')
    ).rstrip('/')
    model = settings.get('chat_model') or os.environ.get('CHAT_MODEL', 'gpt-4o-mini')

    body = {'model': model, 'messages': messages}
    if tools:
        body['tools'] = tools
        body['tool_choice'] = 'auto'

    request = Request(
        f'{base_url}/chat/completions',
        data=json.dumps(body).encode('utf-8'),
        headers={
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {api_key}',
        },
    )

    try:
        with urlopen(request, timeout=90) as response:
            payload = json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'LLM 请求失败 ({exc.code}): {detail[:300]}') from exc
    except URLError as exc:
        raise RuntimeError(f'LLM 网络错误: {exc.reason}') from exc

    return payload['choices'][0]['message']


def run_llm_agent(user_input: str, settings: dict, history: list | None = None):
    """LLM 工具循环：模型决定调用哪个工具，执行后把结果回填给模型。"""
    history = history or []
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}]
    for item in history[-MAX_HISTORY:]:
        messages.append({'role': item['role'], 'content': item['content']})
    messages.append({'role': 'user', 'content': user_input})

    for _ in range(MAX_STEPS):
        message = chat_completion(messages, settings, tools=TOOLS)
        messages.append(message)

        if not message.get('tool_calls'):
            answer = message.get('content') or '我执行了工具但没有生成文字回答。'
            history = history + [
                {'role': 'user', 'content': user_input},
                {'role': 'assistant', 'content': answer},
            ]
            return answer, history[-MAX_HISTORY:]

        for call in message['tool_calls']:
            name = call['function']['name']
            try:
                args = json.loads(call['function'].get('arguments') or '{}')
                result = execute_tool(name, args, settings)
            except Exception as exc:
                result = f'工具执行失败: {exc}'

            if len(result) > MAX_OUTPUT_LENGTH:
                result = result[:MAX_OUTPUT_LENGTH] + '\n\n... (输出已截断)'

            messages.append({
                'role': 'tool',
                'tool_call_id': call['id'],
                'content': result,
            })

    return '达到最大工具调用次数，请简化问题后重试。', history
