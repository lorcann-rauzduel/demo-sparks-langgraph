"""Read the history of a run, then replay it from the checkpoint taken after the search, with outdated passages removed."""
from importlib import import_module

from common import newest_version

graph = import_module("04_correction_loop").graph

config = {"configurable": {"thread_id": "replay-leave"}}
graph.invoke({"topic": "Leave"}, config)

history = list(graph.get_state_history(config))       # newest first
for snapshot in reversed(history):
    v = snapshot.values
    print(f"step {snapshot.metadata['step']:>2} next={snapshot.next} "
          f"attempts={v.get('attempts')} problems={v.get('problems')}")

# The checkpoint taken after the search, before the first draft.
after_search = next(s for s in history if s.next == ("write_section",))
print("sources found:", [p["source"] for p in after_search.values["passages"]])

kept = [p for p in after_search.values["passages"] if newest_version(p["source"]) == p["source"]]
fork = graph.update_state(after_search.config, {"passages": kept})
final = graph.invoke(None, fork)
print("replayed from step", after_search.metadata["step"], "with", [p["source"] for p in kept],
      "-> problems:", final["problems"] or "none", "| attempts:", final["attempts"])
