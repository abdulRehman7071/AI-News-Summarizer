from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

class GroqLLM:
    def __init__(self):
        load_dotenv()

    def get_llm(self):
        try:
            self.groq_api_key = os.getenv("GROQ_API_KEY")

            if not self.groq_api_key:
                raise ValueError("GROQ_API_KEY is missing in the environment variables.")

            llm = ChatGroq(
                api_key=self.groq_api_key,
                model="qwen/qwen3-32b",
                temperature=0
            )
            return llm

        except Exception as e:
            print(f"Error loading Groq API key: {e}")
            raise ValueError(f"Error Occurred with Exception: {e}")
