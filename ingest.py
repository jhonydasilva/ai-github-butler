"""Read public repository snapshots and build the local Chroma index."""
import hashlib
import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent
KNOWLEDGE = BASE / 'knowledge'
MODEL = 'text-embedding-3-small'
CHUNK_SIZE = 500
OVERLAP = 50
MARKER = re.compile(r'^<!-- source: (\{.*\}) -->$')


def read_sources():
    for path in sorted(KNOWLEDGE.glob('*.md')):
        meta, lines = None, []
        for line in path.read_text(encoding='utf-8').splitlines(keepends=True):
            match = MARKER.fullmatch(line.rstrip('\r\n'))
            if match:
                if meta is not None and lines:
                    yield meta, ''.join(lines)
                raw = json.loads(match.group(1))
                repo, file, ref = (raw[k] for k in ('repo', 'file', 'ref'))
                if not re.fullmatch(r'[\w.-]+/[\w.-]+', repo):
                    raise ValueError('Invalid repository: ' + repo)
                if not re.fullmatch(r'[\w./ -]+', file) or file.startswith('/') or '..' in file.split('/'):
                    raise ValueError('Invalid source path: ' + file)
                if not re.fullmatch(r'[0-9a-fA-F]{40}', ref):
                    raise ValueError('Use a full commit SHA.')
                meta, lines = dict(repo=repo, file=file, ref=ref), []
            elif meta is not None:
                lines.append(line)
            elif line.strip():
                raise ValueError('Missing source marker: ' + path.name)
        if meta is not None and lines:
            yield meta, ''.join(lines)


def revision():
    payload = json.dumps(list(read_sources()), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(f'{MODEL}:{CHUNK_SIZE}:{OVERLAP}:{payload}'.encode()).hexdigest()


def chunks(text):
    # tiktoken is installed by langchain-openai.
    import tiktoken
    enc = tiktoken.get_encoding('cl100k_base')
    ids = enc.encode_ordinary(text)
    if not ids:
        return
    decoded, offsets = enc.decode_with_offsets(ids)
    if decoded != text:
        raise ValueError('Tokenizer round trip failed.')
    for start in range(0, len(ids), CHUNK_SIZE - OVERLAP):
        end = min(start + CHUNK_SIZE, len(ids))
        a = offsets[start]
        b = offsets[end] if end < len(ids) else len(text)
        part = text[a:b]
        if part.strip():
            yield part, text.count('\n', 0, a) + 1
        if end == len(ids):
            break


def build_index():
    import chromadb
    from langchain_openai import OpenAIEmbeddings
    documents = []
    for meta, text in read_sources():
        for part, line in chunks(text):
            metadata = {**meta, 'start_line': line}
            digest = hashlib.sha256(json.dumps([metadata, part], sort_keys=True).encode()).hexdigest()
            documents.append((digest, part, metadata))
    if not documents:
        raise ValueError('The knowledge directory is empty.')
    documents = list({row[0]: row for row in documents}.values())
    client = chromadb.PersistentClient(path=str(BASE / 'chroma_db'))
    collection = client.get_or_create_collection(
        name='butler_' + revision()[:24], embedding_function=None,
        metadata={'hnsw:space': 'cosine'})
    if collection.count() != len(documents):
        embed = OpenAIEmbeddings(model=MODEL)
        for i in range(0, len(documents), 64):
            batch = documents[i:i+64]
            texts = [row[1] for row in batch]
            collection.upsert(ids=[row[0] for row in batch], documents=texts,
                              metadatas=[row[2] for row in batch], embeddings=embed.embed_documents(texts))
    return collection


if __name__ == '__main__':
    from dotenv import load_dotenv
    load_dotenv()
    print('Indexed chunks:', build_index().count())
