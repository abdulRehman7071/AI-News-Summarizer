from langgraph.graph import StateGraph, START, END
from src.states.blog_state import BlogState
from src.nodes.blog_node import BlogNode
from src.llms.groqllm import GroqLLM


class GraphBuilder:
    """
    Builds LangGraph workflows for blog generation, including multilingual output.
    """

    def __init__(self, llm):
        self.llm = llm

    def build_topic_graph(self):
        """
        Build basic blog generation graph:
        START → title_creation → content_creation → END
        """
        graph = StateGraph(BlogState)

        node = BlogNode(self.llm)

        graph.add_node("title_creation", node.title_creation)
        graph.add_node("content_creation", node.content_creation)

        graph.add_edge(START, "title_creation")
        graph.add_edge("title_creation", "content_creation")
        graph.add_edge("content_creation", END)

        return graph.compile()

    def build_language_graph(self):
        """
        Build multilingual blog workflow:
        START → title → content → route → {hindi, french} → END
        """
        graph = StateGraph(BlogState)
        node = BlogNode(self.llm)

        # Core generation nodes
        graph.add_node("title_creation", node.title_creation)
        graph.add_node("content_creation", node.content_creation)

        # Pass-through routing node
        graph.add_node("route", lambda state: state)

        # Translation nodes (inject language override)
        graph.add_node(
            "hindi_translation",
            lambda state: node.translation({**state, "current_language": "hindi"})
        )

        graph.add_node(
            "french_translation",
            lambda state: node.translation({**state, "current_language": "french"})
        )

        # Flow edges
        graph.add_edge(START, "title_creation")
        graph.add_edge("title_creation", "content_creation")
        graph.add_edge("content_creation", "route")

        # Conditional routing
        graph.add_conditional_edges(
            "route",
            node.route_decision,
            {
                "hindi": "hindi_translation",
                "french": "french_translation",
                "end": END
            }
        )

        graph.add_edge("hindi_translation", END)
        graph.add_edge("french_translation", END)

        return graph.compile()

    def setup_graph(self, usecase: str):
        """
        Select graph based on usecase.
        """
        if usecase == "topic":
            return self.build_topic_graph()

        if usecase == "language":
            return self.build_language_graph()

        raise ValueError(f"Unknown usecase: {usecase}")


# ---- EXPORT FOR LANGGRAPH STUDIO ----
_llm = GroqLLM().get_llm()
_builder = GraphBuilder(_llm)
blog_generation_agent = _builder.build_topic_graph()
