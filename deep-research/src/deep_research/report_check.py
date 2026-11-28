"""The fixed check of the report: plain Python, no model, so it runs every time."""

import re

URL = re.compile(r"https?://[^\s\]\)>,]+")


def find_urls(text: str) -> set[str]:
    return set(URL.findall(text))


def find_problems(report: str, notes: list[str], max_words: int) -> list[str]:
    """List what is wrong with the report. An empty list means the report can go to the user."""
    cited = find_urls(report)
    known = {url for note in notes for url in find_urls(note)}
    problems = []
    if not cited:
        problems.append("no source is cited")
    if invented := cited - known:
        problems.append(f"these URLs are not in the notes: {', '.join(sorted(invented))}")
    if len(report.split()) > max_words:
        problems.append(f"the answer is longer than {max_words} words")
    return problems
