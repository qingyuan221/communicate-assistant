import argparse
import sys
from pathlib import Path

from .agent import run_agent
from .ingest import ingest
from .search import search_notes
from .tools import execute_tool


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(
        description='知识笔记管理工具 - 检索与智能问答'
    )
    subparsers = parser.add_subparsers(dest='command', help='子命令')

    ingest_parser = subparsers.add_parser('ingest', help='摄入笔记文件')
    ingest_parser.add_argument(
        '--notes-dir',
        default='notes/',
        help='笔记目录路径 (默认: notes/)'
    )
    ingest_parser.add_argument(
        '--db-path',
        default='data/agent.db',
        help='数据库路径 (默认: data/agent.db)'
    )

    search_parser = subparsers.add_parser('search', help='搜索笔记')
    search_parser.add_argument('query', help='搜索查询')
    search_parser.add_argument('--top-k', type=int, default=5, help='返回结果数量 (默认: 5)')
    search_parser.add_argument('--alpha', type=float, default=0.65, help='向量权重 (0-1, 默认: 0.65)')
    search_parser.add_argument('--db-path', default='data/agent.db', help='数据库路径 (默认: data/agent.db)')

    ask_parser = subparsers.add_parser('ask', help='智能问答（单次）')
    ask_parser.add_argument('question', nargs='+', help='问题或指令')
    ask_parser.add_argument('--db-path', default='data/agent.db', help='数据库路径 (默认: data/agent.db)')

    chat_parser = subparsers.add_parser('chat', help='交互式对话')
    chat_parser.add_argument('--db-path', default='data/agent.db', help='数据库路径 (默认: data/agent.db)')

    archive_parser = subparsers.add_parser('archive', help='归档文档')
    archive_parser.add_argument('identifier', help='文档路径或标题')
    archive_parser.add_argument('--apply', action='store_true', help='真正执行归档，默认只预览')
    archive_parser.add_argument('--dest', default='archive', help='归档目录 (默认: archive)')
    archive_parser.add_argument('--notes-dir', default='notes/', help='笔记目录路径 (默认: notes/)')
    archive_parser.add_argument('--db-path', default='data/agent.db', help='数据库路径 (默认: data/agent.db)')

    summarize_parser = subparsers.add_parser('summarize', help='生成文档摘要')
    summarize_parser.add_argument('identifier', help='文档路径或标题')
    summarize_parser.add_argument('--write', action='store_true', help='将摘要写入文件，默认只显示')
    summarize_parser.add_argument('--max-chars', type=int, default=600, help='摘要最大字符数 (默认: 600)')
    summarize_parser.add_argument('--notes-dir', default='notes/', help='笔记目录路径 (默认: notes/)')
    summarize_parser.add_argument('--db-path', default='data/agent.db', help='数据库路径 (默认: data/agent.db)')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command == 'ingest':
        _cmd_ingest(args)
    elif args.command == 'search':
        _cmd_search(args)
    elif args.command == 'ask':
        _cmd_ask(args)
    elif args.command == 'chat':
        _cmd_chat(args)
    elif args.command == 'archive':
        _cmd_archive(args)
    elif args.command == 'summarize':
        _cmd_summarize(args)
    else:
        print(f'未知命令: {args.command}')
        sys.exit(1)


def _require_db(db_path: str):
    if not Path(db_path).exists():
        print('错误: 数据库不存在，请先运行: python -m agent.cli ingest')
        sys.exit(1)


def _cmd_ingest(args):
    """执行摄入命令"""
    settings = {
        'notes_dir': args.notes_dir,
        'db_path': args.db_path
    }

    db_dir = Path(args.db_path).parent
    db_dir.mkdir(parents=True, exist_ok=True)

    print(f'扫描目录: {args.notes_dir}')
    print(f'数据库: {args.db_path}')
    print('-' * 50)

    stats = ingest(settings)

    print('统计结果:')
    print(f'  新增: {stats["added"]}')
    print(f'  更新: {stats["updated"]}')
    print(f'  跳过: {stats["skipped"]}')
    print(f'  清理: {stats["pruned"]}')

    total = stats['added'] + stats['updated'] + stats['skipped'] + stats['pruned']
    print(f'  总计处理: {total} 个文件')


def _cmd_search(args):
    """执行搜索命令"""
    _require_db(args.db_path)
    settings = {'db_path': args.db_path}

    print(f'搜索: "{args.query}"')
    print(f'参数: top_k={args.top_k}, alpha={args.alpha}')
    print('-' * 50)

    results = search_notes(args.query, settings, top_k=args.top_k, alpha=args.alpha)

    if not results:
        print('没有找到相关内容')
        return

    print(f'找到 {len(results)} 条结果:\n')

    for i, result in enumerate(results, 1):
        title = result['title']
        heading = result['heading']
        display_title = f"{title} > {heading}" if heading else title

        print(f"{i}. {display_title}")
        print(f"   路径: {result['path']}")
        print(f"   相关度: {result['score']:.3f}")
        print(f"   片段: {result['snippet']}")
        print()


def _cmd_ask(args):
    """执行单次问答"""
    _require_db(args.db_path)
    settings = {'db_path': args.db_path}
    question = ' '.join(args.question)

    print(f'问题: {question}')
    print('-' * 50)

    response, _ = run_agent(question, settings)
    print(response)


def _cmd_chat(args):
    """启动交互式对话"""
    _require_db(args.db_path)
    settings = {'db_path': args.db_path}

    print('智能笔记助手 - 交互模式')
    print('提示: 输入 exit / quit / 退出 结束对话')
    print('=' * 50)

    history = []

    while True:
        try:
            user_input = input('\n你: ').strip()

            if user_input.lower() in ['exit', 'quit', '退出']:
                print('再见！')
                break

            if not user_input:
                continue

            response, history = run_agent(user_input, settings, history)
            print(f'\n助手:\n{response}')
            print('\n' + '-' * 50)

        except KeyboardInterrupt:
            print('\n\n再见！')
            break
        except Exception as exc:
            print(f'\n错误: {exc}')
            continue


def _cmd_archive(args):
    """执行归档命令"""
    _require_db(args.db_path)
    settings = {
        'db_path': args.db_path,
        'notes_dir': args.notes_dir,
    }
    result = execute_tool('archive_document', {
        'identifier': args.identifier,
        'destination': args.dest,
        'apply': args.apply,
    }, settings)
    print(result)


def _cmd_summarize(args):
    """执行摘要命令"""
    _require_db(args.db_path)
    settings = {
        'db_path': args.db_path,
        'notes_dir': args.notes_dir,
        'data_dir': '.agent_data',
    }
    result = execute_tool('summarize_document', {
        'identifier': args.identifier,
        'max_chars': args.max_chars,
        'write': args.write,
    }, settings)
    print(result)


if __name__ == '__main__':
    main()
