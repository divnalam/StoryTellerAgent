import asyncio
import uuid
import os

from dotenv import load_dotenv

from google.genai import types

from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini
from google.adk.runners import Runner
from google.adk.runners import InMemoryRunner
from google.adk.sessions import InMemorySessionService

from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from mcp import StdioServerParameters

from google.adk.apps.app import App, ResumabilityConfig
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools import AgentTool

print("✅ ADK components imported successfully.")

load_dotenv()

retry_config = types.HttpRetryOptions(
    attempts=5,  # Maximum retry attempts
    exp_base=7,  # Delay multiplier
    initial_delay=1,
    http_status_codes=[429, 500, 503, 504],  # Retry on these HTTP errors
)

story_teller_agent = LlmAgent(
    name="story_teller_agent",
    model=Gemini(model="gemini-2.5-flash-lite", retry_options=retry_config),
    instruction="""
    You are a story teller agent for toddlers. When you are given a context you have to generate
    a simple story that can be understood and engaging for toddler. Use as many animal characters
    as possible. Keep the story short and to the point. Use simple language and avoid complex words.
    Make sure to never use abusive language or words.
    """
)


async def main() -> None:
    runner = InMemoryRunner(agent=story_teller_agent)
    response = await runner.run_debug("Generate a story about being truthful and honest.")
    print(response)


if __name__ == "__main__":
    asyncio.run(main())