import zipfile

from agent.ingest import ingest
from agent.search import search_notes
from agent.storage import Storage


DOCX_XML = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>机器学习笔记</w:t></w:r></w:p>
    <w:p><w:r><w:t>向量检索和分块策略是重点。</w:t></w:r></w:p>
  </w:body>
</w:document>
'''


def make_docx(path):
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            '[Content_Types].xml',
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>',
        )
        archive.writestr('word/document.xml', DOCX_XML)


def test_ingest_and_search_docx(tmp_path):
    notes_dir = tmp_path / 'notes'
    notes_dir.mkdir()
    make_docx(notes_dir / 'note.docx')

    settings = {
        'notes_dir': str(notes_dir),
        'db_path': str(tmp_path / 'index.db'),
        'data_dir': str(tmp_path / '.agent_data'),
        'embedding_provider': 'local',
    }

    stats = ingest(settings)
    assert stats['added'] == 1

    storage = Storage(settings['db_path'])
    file_count, chunk_count = storage.counts()
    assert file_count == 1
    assert chunk_count >= 1

    results = search_notes('向量检索', settings, top_k=1)
    assert len(results) == 1
    assert 'note.docx' in results[0]['path']
    assert '向量检索' in results[0]['snippet']
