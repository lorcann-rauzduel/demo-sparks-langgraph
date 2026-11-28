from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langgraph.graph import END
from langgraph.types import Send

from deep_research.graph import after_check, after_supervisor, build_graph
from deep_research.settings import Settings


def web_search(query: str) -> str:
    """Search the web."""
    return "no results"


class ModelThatMustNotBeCalled(GenericFakeChatModel):
    def invoke(self, *args, **kwargs):
        raise AssertionError("the model was called")

    def with_structured_output(self, *args, **kwargs):
        raise AssertionError("the model was called")


def test_each_topic_goes_to_its_own_researcher():
    assert after_supervisor({"topics": ["a", "b"]}) == [
        Send("research", {"topic": "a"}),
        Send("research", {"topic": "b"}),
    ]


def test_no_topic_means_the_report_is_written():
    assert after_supervisor({"topics": []}) == "write_report"


def test_a_problem_sends_the_report_back_once():
    assert after_check({"problems": ["no source is cited"], "rewrites": 0}, max_rewrites=1) == "write_report"
    assert after_check({"problems": ["no source is cited"], "rewrites": 1}, max_rewrites=1) == END


def test_a_correct_report_ends_the_run():
    assert after_check({"problems": [], "rewrites": 0}, max_rewrites=1) == END


def test_the_supervisor_stops_at_the_round_limit_without_calling_the_model():
    builder = build_graph(ModelThatMustNotBeCalled(messages=iter([])), Settings(max_rounds=2), web_search)
    supervisor = builder.nodes["supervisor"].runnable
    assert supervisor.invoke({"rounds": 2, "brief": "b", "notes": []}) == {"topics": []}
