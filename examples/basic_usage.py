"""Basic usage example for lumichy-agent.

Run with:  python examples/basic_usage.py
Requires OPENAI_API_KEY (or ANTHROPIC_API_KEY) in the environment / .env.
"""

import os

from dotenv import load_dotenv

from lumichy_agent import Agent, ExecutionContext, build_provider


def main() -> None:
    load_dotenv()
    provider = build_provider(os.environ.get("DEFAULT_PROVIDER", "openai"))

    agent = Agent(
        provider,
        context=ExecutionContext(),
        use_planning=True,
        system_prompt="You are lumichy-agent, a concise and helpful assistant.",
    )

    result = agent.run("List three useful Python stdlib modules and what they do.")
    print(result.output)
    print(f"\n[tool calls: {result.tool_calls}, tokens: {result.tokens_used}]")


if __name__ == "__main__":
    main()
