import streamlit as st
import torch
from config import MAX_NEW_TOKENS_GEN, TEMPERATURE, TOP_P, REPETITION_PENALTY

def generate_answer(query, context_docs, gen_model, tokenizer):
    """Generates an answer using the LLM based on query and context."""
    if not context_docs:
        return "我无法找到相关文档来回答您的问题。"
    if not gen_model or not tokenizer:
         st.error("生成模型或分词器不可用。")
         return "错误：生成组件未加载。"

    context = "\n\n---\n\n".join([doc['content'] for doc in context_docs]) # Combine retrieved docs

    prompt = f"""你是一位专业的医学知识助手。请根据提供的上下文文档，准确、简洁地回答用户的问题。

【重要要求】
1. 仅使用上下文文档中的信息，不要编造或添加外部知识
2. 如果上下文中没有答案，明确说明"根据提供的文档无法回答此问题"
3. 答案要准确、专业、简洁，避免冗余信息
4. 保持医学专业性，使用准确的医学术语
5. 直接回答问题，不要添加不必要的解释或背景信息
6. 如果上下文信息不足，不要强行推断

【上下文文档】
{context}

【用户问题】
{query}

【答案】
"""
    try:
        inputs = tokenizer(prompt, return_tensors="pt").to(gen_model.device)
        with torch.no_grad():
            outputs = gen_model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS_GEN,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                repetition_penalty=REPETITION_PENALTY,
                pad_token_id=tokenizer.eos_token_id # Important for open-end generation
            )
        # Decode only the newly generated tokens, excluding the prompt
        response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        return response.strip()
    except Exception as e:
        st.error(f"文本生成过程中出错: {e}")
        return "抱歉，我在生成答案时遇到了错误。" 


