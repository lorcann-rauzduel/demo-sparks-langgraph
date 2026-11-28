"""Every setting of the system, read once from the environment."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    model: str = "groq:openai/gpt-oss-20b"
    # Les limites sont écrites dans le code : le modèle ne peut pas les dépasser.
    max_rounds: int = 2  # tours du superviseur
    max_topics: int = 3  # chercheurs lancés par tour
    max_searches: int = 2  # recherches web par chercheur
    max_rewrites: int = 1  # réécritures demandées par la vérification
    max_words: int = 250  # longueur maximale du rapport
    checkpoint_db: str = "research.db"

    @classmethod
    def from_env(cls) -> "Settings":
        default = cls()
        return cls(
            model=os.environ.get("LLM_MODEL", default.model),
            max_rounds=int(os.environ.get("MAX_ROUNDS", default.max_rounds)),
            max_topics=int(os.environ.get("MAX_TOPICS", default.max_topics)),
            max_searches=int(os.environ.get("MAX_SEARCHES", default.max_searches)),
            max_rewrites=int(os.environ.get("MAX_REWRITES", default.max_rewrites)),
            max_words=int(os.environ.get("MAX_WORDS", default.max_words)),
            checkpoint_db=os.environ.get("CHECKPOINT_DB", default.checkpoint_db),
        )
