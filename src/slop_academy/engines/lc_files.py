"""`lc-files` and `lc-hybrid`: the lc-agent engine searching the corpus as files.

`lc-files` has no index: the model finds files by pattern, searches their lines with a
regular expression and reads line ranges (`slop_academy.file_tools`), and cites the excerpts
it read. It needs neither the vector store nor the embedder for its own work. `lc-hybrid`
has those tools and `search_docs` too, and the model picks. Both keep everything else of
`lc-agent`: the guardrail middleware, the model-call limit of 12, the citation retry and the
structuring step for a prose answer.

Each file tool has its own call limit next to `search_docs`' 6. Past a limit the tool
answers with an error message, as `search_docs` does, so a looping model runs into the
model-call limit instead of filling the window.
"""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware import AgentMiddleware, ToolCallLimitMiddleware

from ..corpus.files import CorpusFiles
from ..file_tools import Caps, FileTools, Scope
from .common import RunState
from .lc_agent import LCAgentEngine

FILE_TOOL_LIMITS = {"find_files": 3, "search_files": 5, "read_file": 5}

FILES_HINT = (
    "\n\nThe documentation is a set of files addressed as <source>/<path>. Find what answers "
    "the question with search_files (a regular expression over the lines; search for one "
    "distinctive word or identifier from the question) and find_files (a glob over the "
    "addresses), then read_file the lines around a match. Answer only from text you read "
    "with read_file, citing its id. Once you have enough to answer, or are sure the files "
    "do not cover the question, you MUST call the Answer tool exactly once with your final "
    "structured answer instead of replying in plain text."
)

HYBRID_HINT = (
    "\n\nYou have two ways to gather documentation. search_docs searches an index by meaning "
    "and suits a question in plain words. search_files (a regular expression over the "
    "lines of the files, addressed as <source>/<path>), find_files (a glob over the "
    "addresses) and read_file (numbered lines of one file) suit a question that names a "
    "function, class, setting, command or file. Cite the ids of the documents the tools "
    "return. Once you have enough to answer, or are sure the documents do not cover the "
    "question, you MUST call the Answer tool exactly once with your final structured answer "
    "instead of replying in plain text."
)


class LCFilesEngine(LCAgentEngine):
    name = "lc-files"
    description = "lc-agent with grep, glob and read over the corpus files, no index"
    search_index = False
    caps = Caps()

    def __init__(self, rt, model: Any = None) -> None:
        super().__init__(rt, model)
        self._files: CorpusFiles | None = None

    def final_step_hint(self) -> str:
        return FILES_HINT

    def corpus_files(self) -> CorpusFiles:
        """The file list, taken once and refreshed for every question, so a file added or
        deleted since shows up; reads always see the file as it is now."""
        if self._files is None:
            self._files = CorpusFiles.from_settings(self.settings)
        else:
            self._files.refresh()
        return self._files

    def scope(self) -> Scope | None:
        """The eval set's retrieval scope, if the runner set one on the retriever: the file
        arm must answer from the same files the index arm searches."""
        spec = getattr(self.rt.retriever, "scope_spec", None)
        if spec is None:
            return None
        sources, include_paths = spec
        return Scope(tuple(sources), dict(include_paths))

    def extra_tools(self, run: RunState) -> list[Any]:
        return FileTools(self.corpus_files(), run, self.caps, self.scope()).tools()

    def extra_middleware(self, run: RunState) -> list[AgentMiddleware]:
        return [
            ToolCallLimitMiddleware(tool_name=name, run_limit=limit)
            for name, limit in FILE_TOOL_LIMITS.items()
        ]


class LCHybridEngine(LCFilesEngine):
    name = "lc-hybrid"
    description = "lc-agent with search_docs over the index and grep, glob and read over files"
    search_index = True

    def final_step_hint(self) -> str:
        return HYBRID_HINT
