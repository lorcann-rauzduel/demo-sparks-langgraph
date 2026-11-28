"""The shared state of the graph, and the two small schemas around it."""

import operator
from typing import Annotated, TypedDict

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field


class Note(TypedDict):
    topic: str
    summary: str


class Board(MessagesState):
    """The board every node reads and writes. messages holds the question and the final report."""

    brief: str
    topics: list[str]
    # Plusieurs chercheurs écrivent dans la même étape : le reducer ajoute leurs notes.
    notes: Annotated[list[Note], operator.add]
    rounds: int
    report: str
    problems: list[str]
    rewrites: int


class ResearchTask(TypedDict):
    """What one researcher receives through Send: its topic, not the board."""

    topic: str


class Decision(BaseModel):
    """The structured answer of the supervisor."""

    done: bool = Field(description="True when the notes are enough to answer the brief.")
    topics: list[str] = Field(default_factory=list, description="At most three new precise topics.")
