"""The graph that LangGraph Studio loads (langgraph.json). Studio brings its own persistence."""

from langchain.chat_models import init_chat_model

from deep_research.graph import build_graph
from deep_research.settings import Settings
from deep_research.web_search import web_search

settings = Settings.from_env()
model = init_chat_model(settings.model, temperature=0, max_retries=8, timeout=60)
graph = build_graph(model, settings, web_search).compile()
