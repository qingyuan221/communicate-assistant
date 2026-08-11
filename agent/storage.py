import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Dict, List, Optional, Tuple


class Storage:
    def __init__(self, db_path: str = "data/agent.db"):
        self.db_path = db_path
        self._init_db()

    @contextmanager
    def _get_connection(self):
        """打开一个带 row_factory 和 foreign_keys 的连接，退出时提交并关闭。"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self):
        """初始化数据库表结构"""
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    path TEXT UNIQUE NOT NULL,
                    title TEXT,
                    mtime REAL,
                    size INTEGER,
                    file_hash TEXT,
                    indexed_at REAL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_id INTEGER REFERENCES files(id) ON DELETE CASCADE,
                    seq INTEGER,
                    heading TEXT,
                    text TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
                    dim INTEGER,
                    vector TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS actions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT,
                    kind TEXT,
                    payload TEXT,
                    undo_payload TEXT
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_files_path ON files(path)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_file_id ON chunks(file_id)")

    def upsert_file(self, path: str, title: str = None, mtime: float = None,
                    size: int = None, file_hash: str = None) -> int:
        """插入或更新文件，返回文件ID"""
        indexed_at = datetime.now().timestamp()

        with self._get_connection() as conn:
            cursor = conn.execute("""
                INSERT INTO files (path, title, mtime, size, file_hash, indexed_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    title = excluded.title,
                    mtime = excluded.mtime,
                    size = excluded.size,
                    file_hash = excluded.file_hash,
                    indexed_at = excluded.indexed_at
                RETURNING id
            """, (path, title, mtime, size, file_hash, indexed_at))

            result = cursor.fetchone()
            return result[0] if result else 0

    def replace_file_chunks(self, file_id: int, chunks: List[Dict]) -> None:
        """替换文件的所有分块"""
        with self._get_connection() as conn:
            conn.execute("DELETE FROM chunks WHERE file_id = ?", (file_id,))

            for seq, chunk in enumerate(chunks):
                cursor = conn.execute("""
                    INSERT INTO chunks (file_id, seq, heading, text)
                    VALUES (?, ?, ?, ?)
                    RETURNING id
                """, (file_id, seq, chunk.get('heading', ''), chunk['text']))

                chunk_id = cursor.fetchone()[0]

                if 'embedding' in chunk:
                    conn.execute("""
                        INSERT INTO embeddings (chunk_id, dim, vector)
                        VALUES (?, ?, ?)
                    """, (chunk_id, len(chunk['embedding']), json.dumps(chunk['embedding'])))

    def file_by_path(self, path: str) -> Optional[Dict]:
        """根据路径获取文件信息"""
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT id, path, title, mtime, size, file_hash, indexed_at
                FROM files WHERE path = ?
            """, (path,))

            row = cursor.fetchone()
            return dict(row) if row else None

    def list_files(self, limit: int = 100) -> List[Dict]:
        """列出最近索引的文件"""
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT id, path, title, mtime, size, file_hash, indexed_at
                FROM files
                ORDER BY indexed_at DESC
                LIMIT ?
            """, (limit,))

            return [dict(row) for row in cursor.fetchall()]

    def counts(self) -> Tuple[int, int]:
        """返回 (文件数, 分块数)"""
        with self._get_connection() as conn:
            file_count = conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
            chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            return file_count, chunk_count

    def get_file_chunks(self, file_id: int) -> List[Dict]:
        """获取文件的所有分块（包含embedding）"""
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT c.id, c.seq, c.heading, c.text, e.dim, e.vector
                FROM chunks c
                LEFT JOIN embeddings e ON c.id = e.chunk_id
                WHERE c.file_id = ?
                ORDER BY c.seq
            """, (file_id,))

            chunks = []
            for row in cursor.fetchall():
                chunk = dict(row)
                if chunk['vector']:
                    chunk['embedding'] = json.loads(chunk['vector'])
                del chunk['vector']
                del chunk['dim']
                chunks.append(chunk)

            return chunks

    def list_all_chunks(self) -> List[Dict]:
        """返回所有分块，附带文件路径、标题和 embedding。"""
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT f.path, f.title, c.seq, c.heading, c.text, e.vector
                FROM chunks c
                JOIN files f ON f.id = c.file_id
                JOIN embeddings e ON e.chunk_id = c.id
                ORDER BY f.path, c.seq
            """)

            chunks = []
            for row in cursor.fetchall():
                chunk = dict(row)
                chunk['embedding'] = json.loads(chunk['vector'])
                del chunk['vector']
                chunks.append(chunk)

            return chunks

    def delete_file(self, path: str) -> bool:
        """删除文件及其所有分块"""
        with self._get_connection() as conn:
            cursor = conn.execute("DELETE FROM files WHERE path = ?", (path,))
            return cursor.rowcount > 0

    def list_all_paths(self) -> List[str]:
        """获取所有文件路径"""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT path FROM files")
            return [row[0] for row in cursor.fetchall()]

    def log_action(self, kind: str, payload: dict, undo_payload: dict = None) -> None:
        """记录操作日志"""
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO actions (created_at, kind, payload, undo_payload)
                VALUES (?, ?, ?, ?)
            """, (
                datetime.now().isoformat(),
                kind,
                json.dumps(payload, ensure_ascii=False),
                json.dumps(undo_payload, ensure_ascii=False) if undo_payload else None,
            ))

    def list_actions(self, limit: int = 10) -> List[Dict]:
        """列出最近的操作日志，按创建时间倒序"""
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT id, created_at, kind, payload, undo_payload
                FROM actions
                ORDER BY created_at DESC
                LIMIT ?
            """, (limit,))

            actions = []
            for row in cursor.fetchall():
                action = dict(row)
                if action['payload']:
                    action['payload'] = json.loads(action['payload'])
                if action['undo_payload']:
                    action['undo_payload'] = json.loads(action['undo_payload'])
                actions.append(action)

            return actions
