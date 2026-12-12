from langchain import tools
from rag_functions import retrieve_context

@tool(response_format="content_and_artifact")
def retrieve_info(query: str):
    """Find relevant passages in indexed documents."""
    return retrieve_context(query)