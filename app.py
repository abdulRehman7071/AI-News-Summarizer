import uvicorn
from fastapi import FastAPI, Request
from dotenv import load_dotenv
import os

from src.graphs.graph_builder import GraphBuilder
from src.llms.groqllm import GroqLLM

# Load .env
load_dotenv()

app = FastAPI()

# Ensure API Key
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")


@app.post("/blogs")
async def generate_blog(request: Request):
    data = await request.json()

    topic = data.get("topic")
    language = data.get("language", "").lower()

    if not topic:
        return {"error": "topic is required"}

    # Initialize LLM
    llm = GroqLLM().get_llm()
    graph_builder = GraphBuilder(llm)

    # Choose graph based on language
    if language and language in ["hindi", "french"]:
        graph = graph_builder.setup_graph(usecase="language")
        current_language = language
    else:
        graph = graph_builder.setup_graph(usecase="topic")
        current_language = "en"

    # Run graph
    result = graph.invoke({
        "topic": topic,
        "current_language": current_language,
    })

    return {"data": result}
