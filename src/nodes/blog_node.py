from src.states.blog_state import BlogState, BlogDict
from langchain_core.messages import HumanMessage, SystemMessage

class BlogNode:
    """
    A class to represent nodes used for blog generation.
    """

    def __init__(self, llm):
        self.llm = llm

    def title_creation(self, state: BlogState):
        topic = state.get("topic")

        if not topic:
            raise ValueError("Topic is missing in BlogState.")

        prompt = (
            f"You are an expert blog content writer. "
            f"Generate an SEO-friendly blog title for the topic: **{topic}**. "
            f"Use clear and engaging language."
        )

        response = self.llm.invoke(prompt)

        return {
            "blog": {
                "title": response.content.strip(),
                "content": ""
            }
        }

    def content_creation(self, state: BlogState):
        topic = state.get("topic")
        blog = state.get("blog", {})

        title = blog.get("title")

        if not topic:
            raise ValueError("Topic is missing in BlogState.")

        if not title:
            raise ValueError("Blog title missing. Run title_creation first.")

        prompt = (
            f"You are an expert blog content writer.\n"
            f"Write a complete, long-form, SEO-optimized blog post in Markdown.\n\n"
            f"Title: **{title}**\n"
            f"Topic: **{topic}**\n\n"
            f"Requirements:\n"
            f"- Clear structure with sections\n"
            f"- Engaging introduction\n"
            f"- Use Markdown formatting\n"
            f"- Add bullet points and examples\n"
            f"- Add a conclusion\n"
        )

        response = self.llm.invoke(prompt)

        return {
            "blog": {
                "title": title,
                "content": response.content.strip()
            }
        }

    def translation(self, state: BlogState):
        blog = state.get("blog", {})
        language = state.get("current_language")

        title = blog.get("title")
        content = blog.get("content")

        if not title or not content:
            raise ValueError("Missing blog content for translation.")

        # ----------- SAFE PROMPT (NO JSON EXAMPLES!) -----------
        prompt = f"""
    Translate the blog title and content into {language}.
    Keep the meaning, tone, and structure.

    Return ONLY the translated version.
    """

        llm = self.llm.with_structured_output(BlogDict)

        result = llm.invoke(
            f"Title:\n{title}\n\nContent:\n{content}\n\n{prompt}"
        )

        return {"blog": {
            "title": result["title"],
            "content": result["content"]
        }}

    def route_decision(self, state: BlogState) -> str:
        """
        Decides which translation node to route to.
        """
        lang = state.get("current_language", "en").lower()

        if lang == "hindi":
            return "hindi"
        if lang == "french":
            return "french"

        # No translation (English) → Go straight to END
        return "end"
