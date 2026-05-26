import streamlit as st
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

import ast 

def parse_bailian_response(response_content):
    """清洗器'"""
    data = response_content
    
    # 1. 如果是字符串，尝试解析成列表
    if isinstance(data, str):
        data = data.strip()
        if data.startswith("["):
            try:
                import ast
                data = ast.literal_eval(data)
            except Exception:
                pass
                
    # 2. 如果是列表，直接遍历提取最终文本
    if isinstance(data, list):
        final_text = ""
        for block in data:
            if isinstance(block, dict):
                # 🎯 精准命中截图中的结构：只提取 type 为 text 或 output_text 的内容
                if block.get("type") in ["text", "output_text"] and "text" in block:
                    final_text += block["text"]
        
        # 如果成功提取到了文本，就返回它
        if final_text:
            return final_text
            
    return str(response_content)
# 1. 页面基本配置
st.set_page_config(page_title="跨境电商策略助手", page_icon="📊", layout="centered")
st.title("📊 跨境电商智能助手")
st.caption("基于《跨境电商省赛报告》知识库构建 | 支持数据查询与运营策略建议")

load_dotenv()
api_key = os.getenv("DASHSCOPE_API_KEY")
MY_KNOWLEDGE_BASE_ID = "92a9rktjn7"

@st.cache_resource
def get_llm():
    return ChatOpenAI(
        model="qwen3.6-plus", 
        openai_api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature=0.3,     
        model_kwargs={
            "tools": [{
                "type": "file_search",
                "vector_store_ids": [MY_KNOWLEDGE_BASE_ID]
            }]
        }
    )

# 3. 初始化聊天历史与系统提示词
if "messages" not in st.session_state:
    # 核心：通过系统提示词精准控制模型的回答逻辑
    sys_prompt = """你是一个跨境电商知识库的智能助手。
    解答用户问题时，请严格遵守以下逻辑：
    1. 【知识库优先】：优先使用 file_search 工具检索关联的报告文档，并基于报告里的真实数据、图表结论来回答。
    2. 【标注来源】：如果引用了报告中的数据，请顺带提及（例如：“根据报告中的数据...”）。
    3. 【自主建议拓展】：如果用户要求提供策略建议，或者知识库中的信息不够全面，你可以利用自身的专业电商知识进行补充。
    4. 【明确界限】：当你使用自身通用知识进行发散和建议时，必须在回答中明确标注，例如：“报告中未详细提及此细节，但基于行业经验，我建议...” 或者 “补充策略建议（非报告原生数据）：...”。
    """
    st.session_state.messages = [SystemMessage(content=sys_prompt)]

# 4. 渲染历史对话 
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user", avatar="👤"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(msg.content)

# 5. 处理用户新输入
if user_input := st.chat_input("请输入您的问题（例如：这个项目的核心竞争力是什么？）"):
    
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)
    
    st.session_state.messages.append(HumanMessage(content=user_input))
    
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("正在检索知识库并思考最佳建议..."):
            try:
                llm = get_llm()
            
                raw_response = llm.invoke(st.session_state.messages)
                
                #  核心：调用刚才写的清洗器，提取纯净文本
                clean_text = parse_bailian_response(raw_response.content)
                
                # 在界面上输出干净美观的 Markdown 文本
                st.markdown(clean_text)
                
                # 注意：存入历史上下文的也要是干净文本，否则下次提问会带上乱码
                st.session_state.messages.append(AIMessage(content=clean_text))
                
            except Exception as e:
                st.error(f"API 调用发生错误: {e}")