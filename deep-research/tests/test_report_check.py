from deep_research.report_check import find_problems

NOTES = ["Dropbox uses DSPy for its relevance judge [https://dropbox.tech/dspy]."]


def test_a_sourced_report_has_no_problem():
    assert find_problems("Dropbox uses DSPy [https://dropbox.tech/dspy].", NOTES, max_words=50) == []


def test_a_report_without_source_is_rejected():
    assert find_problems("Dropbox uses DSPy.", NOTES, max_words=50) == ["no source is cited"]


def test_a_url_that_no_note_contains_is_an_invented_source():
    problems = find_problems("OpenAI uses DSPy [https://openai.com/dspy].", NOTES, max_words=50)
    assert problems == ["these URLs are not in the notes: https://openai.com/dspy"]


def test_a_report_longer_than_the_limit_is_rejected():
    report = "word " * 30 + "[https://dropbox.tech/dspy]"
    assert find_problems(report, NOTES, max_words=10) == ["the answer is longer than 10 words"]
