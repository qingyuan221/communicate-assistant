import argparse
import sys
from pathlib import Path
from .ingest import ingest
from .search import search_notes


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(
        description='知识笔记管理工具 - 向量检索'
    )
    subparsers = parser.add_subparsers(dest='command', help='子命令')
    
    # ingest 命令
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
    
    # search 命令
    search_parser = subparsers.add_parser('search', help='搜索笔记')
    search_parser.add_argument(
        'query',
        help='搜索查询'
    )
    search_parser.add_argument(
        '--top-k',
        type=int,
        default=5,
        help='返回结果数量 (默认: 5)'
    )
    search_parser.add_argument(
        '--alpha',
        type=float,
        default=0.65,
        help='向量权重 (0-1, 默认: 0.65)'
    )
    search_parser.add_argument(
        '--db-path',
        default='data/agent.db',
        help='数据库路径 (默认: data/agent.db)'
    )
    
    # 解析参数
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # 处理命令
    if args.command == 'ingest':
        _cmd_ingest(args)
    elif args.command == 'search':
        _cmd_search(args)
    else:
        print(f'未知命令: {args.command}')
        sys.exit(1)


def _cmd_ingest(args):
    """执行摄入命令"""
    settings = {
        'notes_dir': args.notes_dir,
        'db_path': args.db_path
    }
    
    # 确保数据目录存在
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
    settings = {
        'db_path': args.db_path
    }
    
    # 检查数据库是否存在
    if not Path(args.db_path).exists():
        print('错误: 数据库不存在，请先运行: python -m agent.cli ingest')
        sys.exit(1)
    
    print(f'搜索: "{args.query}"')
    print(f'参数: top_k={args.top_k}, alpha={args.alpha}')
    print('-' * 50)
    
    results = search_notes(args.query, settings, top_k=args.top_k, alpha=args.alpha)
    
    if not results:
        print('没有找到相关内容')
        return
    
    print(f'找到 {len(results)} 条结果:\n')
    
    for i, result in enumerate(results, 1):
        # 格式化输出
        path = result['path']
        title = result['title']
        heading = result['heading']
        snippet = result['snippet']
        score = result['score']
        
        # 标题显示
        if heading:
            display_title = f"{title} > {heading}"
        else:
            display_title = title
        
        # 打印结果
        print(f"{i}. {display_title}")
        print(f"   路径: {path}")
        print(f"   相关度: {score:.3f}")
        print(f"   片段: {snippet}")
        print()


if __name__ == '__main__':
    main()
