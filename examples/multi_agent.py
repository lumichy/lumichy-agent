"""Multi-agent workflow example.

Runs a research agent and a writer agent in sequence: the researcher gathers
facts, the writer turns them into prose. Demonstrates lumichy_agent.workflows.
"""

import os

from dotenv import load_dotenv

from lumichy_agent import Agent, ExecutionContext, build_provider
from lumichy_agent.workflows import run_sequential


def main() -> None:
    load_dotenv()
    provider = build_provider(os.environ.get("DEFAULT_PROVIDER", "openai"))

    researcher = Agent(provider, context=ExecutionContext(),
                       system_prompt="You are a researcher. Return only bullet-point facts.")
    writer = Agent(provider, context=ExecutionContext(),
                   system_prompt="You are a writer. Turn the facts into a short paragraph.")

    results = run_sequential([researcher, writer], "Key facts about the Python GIL")
    for i, r in enumerate(results):
        print(f"--- Agent {i} ---\n{r.output}\n")


if __name__ == "__main__":
    main()
