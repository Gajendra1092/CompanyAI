from dotenv import load_dotenv
load_dotenv()

from langchain.tools import tool
from langchain.messages import SystemMessage
from langchain.messages import ToolMessage
import os

from model import model
from tools import multiply


system_prompt = os.getenv("SYSTEM_PROMPT")

tools = [multiply]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = model.bind_tools(tools)

def llm_call(state: dict):
    """LLM decides whether to call a tool or not"""

    return {
        "messages": [
            model_with_tools.invoke(
                [
                    SystemMessage(
                        content=system_prompt
                    )
                ]
                + state["messages"]
            )
        ],
        "llm_calls": state.get('llm_calls', 0) + 1
    }


response = model.invoke("Say hello in one sentence")
print(response.content)


# Tool Node

def tool_node(state: dict):
    """Performs the tool call"""

    result = []
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
    return {"messages": result}