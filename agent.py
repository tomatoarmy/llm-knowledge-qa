from langchain_core.tools import tool
from rag import retrieve   # 复用你刚写好的检索功能
from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from rag import llm   # 复用 rag.py 里建好的大模型连接


# 工具1：知识库检索（内部就是调你的 RAG 检索）
@tool
def knowledge_search(query: str) -> str:
    """当用户询问公司岗位、个人简历、Diffusion项目等知识库相关问题时，用它检索资料。"""
    return "\n".join(retrieve(query))

# 工具2：计算器
@tool
def calculator(expr: str) -> str:
    """需要做数学计算时使用，输入一个算式字符串，例如 '23*17'。"""
    return str(eval(expr))   # demo用，生产环境不能直接eval

#######################################################################
# if __name__ == "__main__":
#     print("测试 knowledge_search：")
#     print(knowledge_search.invoke("这个岗位薪资多少"))
#     print("\n测试 calculator：")
#     print(calculator.invoke("23*17"))

########################################################################

# ReAct 提示词：教大模型按"思考→动作→观察"的循环来用工具
# 注意：Thought/Action/Observation/Final Answer 这些英文关键词不能改，解析器靠它们识别
template = '''尽你所能回答下面的问题。你可以使用以下工具：

{tools}

请严格使用以下格式：

Question: 你需要回答的问题
Thought: 你的思考过程
Action: 要采取的动作，必须是 [{tool_names}] 中的一个
Action Input: 这个动作的输入
Observation: 动作返回的结果
...（Thought/Action/Action Input/Observation 可以重复多次）
Thought: 我现在知道最终答案了
Final Answer: 对原始问题的最终回答

开始！

之前的对话历史：
{chat_history}

Question: {input}
Thought:{agent_scratchpad}'''

prompt = PromptTemplate.from_template(template)
tools = [knowledge_search, calculator]

# 记忆：把多轮对话存下来，下一轮带上
memory = ConversationBufferMemory(memory_key="chat_history")

# 组装 Agent：大模型 + 工具 + 提示词
agent = create_react_agent(llm, tools, prompt)
executor = AgentExecutor(
    agent=agent,
    tools=tools,
    memory=memory,
    verbose=True,                  # 打印出"思考→动作→观察"全过程
    handle_parsing_errors=True,    # 万一格式出错能自动纠正，不崩
)

if __name__ == "__main__":
    print("=========== 第1轮 ===========")
    r1 = executor.invoke({"input": "这个岗位的薪资是多少？顺便帮我算一下 23*17"})
    print("最终答案：", r1["output"])

    print("\n=========== 第2轮（测多轮记忆）===========")
    r2 = executor.invoke({"input": "我刚才问你的第一个问题是什么？"})
    print("最终答案：", r2["output"])

