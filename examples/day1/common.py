"""Shared pieces for the day 1 demos: the model, the document index and the search function."""
import os
import pathlib
import re

from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CORPUS = pathlib.Path(__file__).parent / "corpus"

# max_retries: the free Groq tier limits tokens per minute; the client waits and retries on 429.
model = init_chat_model(os.environ.get("LLM_MODEL", "groq:openai/gpt-oss-20b"), temperature=0, max_retries=8)


def build_index() -> Chroma:
    """Index the corpus in memory: same splitter settings and embedding model as the LangChain assistant."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    texts, metadatas = [], []
    for path in sorted(CORPUS.glob("*.md")):
        for chunk in splitter.split_text(path.read_text()):
            texts.append(chunk)
            metadatas.append({"source": path.name})
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return Chroma.from_texts(texts, embeddings, metadatas=metadatas)


index = build_index()


def search(query: str, k: int = 4) -> list[dict]:
    """Return the k closest passages, each with its source file."""
    return [{"source": d.metadata["source"], "text": d.page_content} for d in index.similarity_search(query, k=k)]


def cited_sources(text: str) -> set[str]:
    """Sources cited in a draft, written as [file.md]."""
    return set(re.findall(r"\[([\w.-]+\.md)\]", text))


def check_draft(draft: str, passages: list[dict]) -> list[str]:
    """Fixed check, no model: every paragraph cites a source, every cited source was found
    and is the newest version, every number written in the draft appears in a found passage."""
    problems = []
    found = {p["source"] for p in passages}
    found_text = " ".join(p["text"] for p in passages)
    paragraphs = [p for p in draft.split("\n\n") if len(re.sub(r"[#*\s]", "", p)) > 40]   # skip titles
    for i, paragraph in enumerate(paragraphs, 1):
        if not cited_sources(paragraph):
            problems.append(f"paragraph {i} cites no source")
    for source in sorted(cited_sources(draft) - found):
        problems.append(f"{source} is cited but was not found by the search")
    for source in sorted(cited_sources(draft)):
        newer = newest_version(source)
        if newer != source:
            problems.append(f"{source} is outdated, {newer} replaces it")
    for number in sorted(set(re.findall(r"\d+(?:,\d+)?", re.sub(r"\[[^\]]*\]", "", draft)))):
        if number not in found_text:
            problems.append(f"the number {number} appears in no passage")
    return problems


def newest_version(source: str) -> str:
    """conges_2025.md -> conges_2026.md when a newer file of the same policy exists in the corpus."""
    match = re.fullmatch(r"(.+)_(\d{4})\.md", source)
    if not match:
        return source
    versions = sorted(CORPUS.glob(f"{match.group(1)}_*.md"))
    return versions[-1].name if versions else source
