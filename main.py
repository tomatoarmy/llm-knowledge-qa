from fastapi import FastAPI
from pydantic import BaseModel
from rag import ask   # 复用你的 RAG 问答能力

app = FastAPI(title="智能知识库问答服务")

# 定义请求体：前端必须传一个字符串字段 question
class Query(BaseModel):
    question: str

@app.post("/chat")
def chat(q: Query):
    answer = ask(q.question)
    return {"question": q.question, "answer": answer}
