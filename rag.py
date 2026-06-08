import glob
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1) 读 docs/ 下所有 txt，拼成一个文本列表
docs = []
for path in glob.glob("docs/*.txt"):
    with open(path, "r", encoding="utf-8") as f:
        docs.append(f.read())

print(f"读到了 {len(docs)} 个文档")

# 2) 把长文档切成小块（chunk）
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = splitter.create_documents(docs)

print(f"一共切成了 {len(chunks)} 个小块")
print("------ 第 1 个小块长这样 ------")
print(chunks[0].page_content)

#####################################################################
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# 3) 把每个小块转成向量，存进 FAISS 向量库
print("\n正在加载嵌入模型（第一次会联网下载，约100MB，请耐心等）...")
emb = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
vectordb = FAISS.from_documents(chunks, emb)
print("向量库建好了！")

# 4) 检索函数：给一个问题，返回最相关的 k 个小块
def retrieve(q, k=3):
    results = vectordb.similarity_search(q, k=k)
    return [d.page_content for d in results]

# 测试检索（注意：这一步还没用大模型，纯靠向量相似度找）
query = "地质参数反演的平均SSIM是多少？"
print(f"\n问题：{query}")
print("------ 检索到的相关片段 ------")
for i, chunk in enumerate(retrieve(query), 1):
    print(f"[片段{i}] {chunk}\n")

###################################################################
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()  # 读取 .env 里的密钥

# 5) 连接大模型
llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL"),
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    temperature=0,
)

# 受约束的提示词：只准根据资料答，没有就说不知道
prompt = ChatPromptTemplate.from_template(
    "你是严谨的助手。只根据下面的【资料】回答问题，"
    "资料里没有就说“资料中没有相关信息”，绝不编造。\n"
    "【资料】\n{context}\n\n【问题】{question}"
)

# 6) 把"检索"和"生成"串起来：这就是 RAG
def ask(q):
    context = "\n".join(retrieve(q))          # 先检索相关片段
    messages = prompt.format_messages(context=context, question=q)
    return llm.invoke(messages).content       # 再让大模型根据片段作答

if __name__ == "__main__":
    for q in ["地质参数反演的平均SSIM是多少？",
              "这个岗位的薪资是多少？",
              "林知远的女朋友叫什么？"]:
        print(f"\n【问】{q}")
        print(f"【答】{ask(q)}")


