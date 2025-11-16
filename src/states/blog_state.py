from typing_extensions import TypedDict

class BlogDict(TypedDict, total=False):
    title: str
    content: str

class BlogState(TypedDict):
    topic: str
    blog: BlogDict
    current_language: str
