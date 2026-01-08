import json
import re
import torch
from typing import List, Dict, Tuple
from transformers import AutoTokenizer, AutoModelForCausalLM

def identify_document_structure(content: str) -> List[Dict]:
    """
    识别文档的结构化元素，包括标题、子标题、段落等
    特别处理没有正常换行符的长文本
    :param content: 文档内容
    :return: 结构化元素列表
    """
    elements = []
    
    # 首先尝试将连续的文本分割成句子
    sentences = re.split(r'(?<!Dr)(?<!Mr)(?<!Mrs)(?<!Ms)(?<!Jr)(?<!Sr)\.\s+', content)
    
    current_element = {
        'type': 'paragraph',
        'content': '',
        'level': 0
    }
    
    for sentence in sentences:
        sentence = sentence.strip()
        
        # 跳过空句子
        if not sentence:
            continue
        
        # 完整的句子应该包含句号
        if not sentence.endswith('.'):
            sentence += '.'
        
        # 识别标题
        is_title, level = is_title_sentence(sentence)
        if is_title:
            # 保存当前段落
            if current_element['content']:
                elements.append(current_element.copy())
            
            # 创建新标题元素
            current_element = {
                'type': 'heading',
                'content': sentence,
                'level': level
            }
            elements.append(current_element.copy())
            current_element = {
                'type': 'paragraph',
                'content': '',
                'level': level
            }
        else:
            # 普通段落内容
            if current_element['content']:
                current_element['content'] += ' '
            current_element['content'] += sentence
    
    # 添加最后一个段落
    if current_element['content']:
        elements.append(current_element.copy())
    
    return elements

def is_title_sentence(sentence: str) -> Tuple[bool, int]:
    """
    判断一个句子是否是标题，并确定标题级别
    特别处理没有行概念的连续文本
    :param sentence: 文本句子
    :return: (是否是标题, 标题级别)
    """
    if not sentence or len(sentence) > 300:
        return False, 0
    
    # 常见的标题模式（处理连续文本）
    title_patterns = [
        r'^About\s+[A-Z]',    # About 开头
        r'^What\s+is\s+[A-Z]',  # What is 开头
        r'^What\'s\s+[A-Z]',    # What's 开头
        r'^How\s+[A-Z]',      # How 开头
        r'^Causes\s+and\s+risk',  # Causes and risk 开头
        r'^Symptoms',          # Symptoms 开头
        r'^Diagnosis',         # Diagnosis 开头
        r'^Treatment',         # Treatment 开头
        r'^Prevention',        # Prevention 开头
        r'^Key\s+points',     # Key points 开头
        r'^FAQs',              # FAQs 开头
        r'^[A-Z][a-z]+\s+[A-Z][a-z]+\s+[A-Z][a-z]+',  # 三个以上大写单词（如 "Basal Cell Carcinoma"）
        r'^[A-Z][a-z]+(?:-[A-Z][a-z]+)+\s*(?:carcinoma|cancer|disease|syndrome|disorder|illness)',  # 带连字符的疾病名称
    ]
    
    for pattern in title_patterns:
        if re.match(pattern, sentence):
            return True, 1
    
    # 检查是否是医学术语定义（这些通常不是标题）
    if re.match(r'^[A-Za-z]+\s*:\s*', sentence):  # 术语定义模式，如 "Term: Definition..."
        return False, 0
    
    # 检查句子长度（标题通常较短）
    if len(sentence) < 100 and sentence.count(' ') < 20:
        # 检查是否包含常见的标题关键词
        title_keywords = ['About', 'What', 'How', 'Causes', 'Symptoms', 'Diagnosis', 'Treatment', 'Prevention']
        for keyword in title_keywords:
            if sentence.startswith(keyword):
                return True, 1
    
    return False, 0

def extract_medical_entities(content: str) -> List[Dict]:
    """
    提取医疗文本中的关键实体
    :param content: 医疗文本内容
    :return: 提取的实体列表
    """
    entities = []
    
    # 疾病名称模式
    disease_patterns = [
        r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\s*(?:carcinoma|cancer|disease|syndrome|disorder|illness)\b',
        r'\b[A-Z][a-z]+(?:-[A-Z][a-z]+)+\s*(?:carcinoma|cancer|disease|syndrome|disorder|illness)?\b',
    ]
    
    # 症状模式
    symptom_patterns = [
        r'\b(?:signs?|symptoms?)\s+of\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',
        r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:pain|lesion|rash|growth|mass|tumor)\b',
    ]
    
    # 治疗方法模式
    treatment_patterns = [
        r'\b(?:treatment|therapy|surgery|medication)\s+(?:for|of)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',
        r'\b(?:chemotherapy|radiation|immunotherapy|surgery|targeted\s+therapy)\b',
    ]
    
    # 风险因素模式
    risk_patterns = [
        r'\b(?:risk\s+factors?|causes?)\s+(?:for|of)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',
        r'\b(?:exposure\s+to|family\s+history|genetic\s+predisposition)\b',
    ]
    
    patterns = {
        'disease': disease_patterns,
        'symptom': symptom_patterns,
        'treatment': treatment_patterns,
        'risk_factor': risk_patterns
    }
    
    for entity_type, type_patterns in patterns.items():
        for pattern in type_patterns:
            matches = re.finditer(pattern, content, re.IGNORECASE)
            for match in matches:
                entity = match.group().strip()
                entities.append({
                    'type': entity_type,
                    'text': entity,
                    'start': match.start(),
                    'end': match.end()
                })
    
    # 去重
    unique_entities = []
    seen = set()
    for entity in entities:
        key = f"{entity['type']}_{entity['text']}"
        if key not in seen:
            seen.add(key)
            unique_entities.append(entity)
    
    return unique_entities

def generate_structured_document_title(structured_elements: List[Dict], model=None, tokenizer=None) -> str:
    """
    基于结构化元素生成有意义的文档标题
    :param structured_elements: 结构化元素列表
    :param model: Qwen模型
    :param tokenizer: Qwen tokenizer
    :return: 文档标题
    """
    # 优先使用级别1的标题
    for element in structured_elements:
        if element['type'] == 'heading' and element['level'] == 1:
            # 提取标题的核心部分
            title = element['content']
            if title.endswith('.'):
                title = title[:-1]
            return title
    
    # 如果有模型，使用Qwen生成标题
    if model and tokenizer:
        content_preview = ''.join([e['content'] for e in structured_elements[:3]]).strip()[:500]
        if content_preview:
            # 构建提示词
            prompt = f"请为以下医疗文本生成一个简洁准确的标题（不超过20个单词）：\n{content_preview}"
            
            # 生成标题
            response = generate_with_qwen(model, tokenizer, prompt)
            if response:
                return response.strip()
    
    # 如果没有模型或生成失败，使用前100个字符作为标题
    content_preview = ''.join([e['content'] for e in structured_elements[:3]]).strip()
    if content_preview:
        title = content_preview[:100]
        if title.endswith('.'):
            title = title[:-1]
        return title + ('...' if len(content_preview) > 100 else '')
    
    return "无标题文档"

def generate_with_qwen(model, tokenizer, prompt, max_new_tokens=100):
    """
    使用Qwen模型生成文本
    :param model: Qwen模型
    :param tokenizer: Qwen tokenizer
    :param prompt: 提示词
    :param max_new_tokens: 生成的最大token数
    :return: 生成的文本
    """
    try:
        # 构建输入
        messages = [
            {"role": "system", "content": "你是一个专业的医疗文本处理助手。"},
            {"role": "user", "content": prompt}
        ]
        
        # 生成响应
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
        
        generated_ids = model.generate(
            model_inputs.input_ids,
            max_new_tokens=max_new_tokens
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response
    except Exception as e:
        print(f"Qwen模型生成失败: {str(e)}")
        return None

def enhance_medical_entities(content: str, model=None, tokenizer=None) -> List[Dict]:
    """
    使用Qwen模型增强医疗实体提取
    :param content: 医疗文本内容
    :param model: Qwen模型
    :param tokenizer: Qwen tokenizer
    :return: 增强后的实体列表
    """
    # 首先使用正则表达式提取实体
    entities = extract_medical_entities(content)
    
    # 如果有模型，使用Qwen增强实体提取
    if model and tokenizer:
        # 构建提示词
        prompt = f"请从以下医疗文本中提取出所有的疾病、症状、治疗方法和风险因素：\n{content[:1000]}"
        
        # 生成响应
        response = generate_with_qwen(model, tokenizer, prompt, max_new_tokens=200)
        if response:
            # 解析Qwen的响应并合并到实体列表中
            # 这里可以根据实际响应格式进行解析
            pass
    
    return entities

def generate_enhanced_summary(content: str, model=None, tokenizer=None) -> str:
    """
    使用Qwen模型生成增强的摘要
    :param content: 医疗文本内容
    :param model: Qwen模型
    :param tokenizer: Qwen tokenizer
    :return: 增强的摘要
    """
    # 如果有模型，使用Qwen生成摘要
    if model and tokenizer:
        # 构建提示词
        prompt = f"请为以下医疗文本生成一个简洁准确的摘要（不超过300个字符）：\n{content[:1500]}"
        
        # 生成摘要
        response = generate_with_qwen(model, tokenizer, prompt, max_new_tokens=150)
        if response:
            return response.strip()
    
    # 如果没有模型或生成失败，使用前300个字符作为摘要
    return content[:300] + "..." if len(content) > 300 else content

def load_qwen_model():
    """
    加载本地Qwen2.5-0.5B模型和tokenizer
    """
    model_path = "d:/数据挖掘（精简）/4/Qwen2.5-0.5B-Instruct"
    
    print(f"正在加载Qwen2.5-0.5B模型...")
    
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    
    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    
    # 设置生成配置
    model.generation_config = model.generation_config.from_pretrained(
        model_path
    )
    
    print("Qwen2.5-0.5B模型加载完成")
    return model, tokenizer

def get_optimal_chunk_size(total_length, target_chunks=50):
    """
    根据总长度计算最优的块大小，目标是生成合理数量的文档
    """
    # 计算基本块大小
    base_chunk_size = total_length // target_chunks
    
    # 调整块大小到合理范围（5000-15000字符）
    chunk_size = max(5000, min(15000, base_chunk_size))
    
    return chunk_size

def smart_split(content, min_chunk_size=8000, max_chunk_size=12000):
    """
    智能分割文本，保持段落完整性
    :param content: 输入文本
    :param min_chunk_size: 最小块大小
    :param max_chunk_size: 最大块大小
    :return: 分割后的文本块列表
    """
    if len(content) <= max_chunk_size:
        return [content]
    
    chunks = []
    current_pos = 0
    
    while current_pos < len(content):
        # 尝试在max_chunk_size位置附近找到合适的分割点
        end_pos = min(current_pos + max_chunk_size, len(content))
        
        # 寻找分割点：优先考虑句号+空格
        split_pos = content.rfind('. ', current_pos, end_pos)
        
        if split_pos == -1:
            # 如果找不到句号+空格，尝试逗号+空格
            split_pos = content.rfind(', ', current_pos, end_pos)
            
        if split_pos == -1 or split_pos - current_pos < min_chunk_size:
            # 如果找不到合适的分割点或小于最小块大小，直接截断
            split_pos = current_pos + max_chunk_size
        else:
            # 包含完整的句子
            split_pos += 2  # 包含句号和空格
        
        # 添加当前块
        chunks.append(content[current_pos:split_pos])
        
        # 更新当前位置
        current_pos = split_pos
    
    # 处理最后一个块
    if current_pos < len(content):
        chunks.append(content[current_pos:])
    
    return chunks

def convert_medical_data(use_qwen=True):
    # 读取GraphRAG-Bench的医疗数据集
    with open('d:\\数据挖掘（精简）\\4\\GraphRAG-Benchmark-main\\Datasets\\Corpus\\medical.json', 'r', encoding='utf-8') as f:
        medical_data = json.load(f)
    
    # 提取context字段（这是主要的文档内容）
    context = medical_data.get('context', '')
    
    # 设置合理的文档数量目标（20-30个）
    target_documents = 25
    
    # 计算总长度
    total_length = len(context)
    
    # 计算每个文档的大致长度
    chunk_size = total_length // target_documents
    
    # 设置合理的范围（8000-12000字符）
    min_chunk_size = 8000
    max_chunk_size = 12000
    
    print(f"总长度: {total_length} 字符")
    print(f"目标文档数: {target_documents}")
    print(f"块大小范围: {min_chunk_size} - {max_chunk_size} 字符")
    
    # 直接使用智能分割
    chunks = smart_split(context, min_chunk_size=min_chunk_size, max_chunk_size=max_chunk_size)
    
    print(f"实际生成文档数: {len(chunks)}")
    
    # 加载Qwen模型（如果需要）
    model = None
    tokenizer = None
    if use_qwen:
        model, tokenizer = load_qwen_model()
    
    # 创建结构化文档
    documents = []
    for i, chunk in enumerate(chunks):
        print(f"处理文档 {i+1}/{len(chunks)}")
        
        # 识别当前块的结构
        chunk_structure = identify_document_structure(chunk)
        
        # 生成有意义的标题
        title = generate_structured_document_title(chunk_structure, model, tokenizer)
        
        # 提取关键医学实体
        entities = enhance_medical_entities(chunk, model, tokenizer)
        
        # 生成摘要
        abstract = generate_enhanced_summary(chunk, model, tokenizer)
        
        # 识别主要章节（标题）
        main_sections = []
        for element in chunk_structure:
            if element['type'] == 'heading' and element['level'] <= 2:
                section_title = element['content']
                if section_title.endswith('.'):
                    section_title = section_title[:-1]
                main_sections.append(section_title)
        
        # 创建结构化文档
        doc = {
            "id": str(i),
            "title": title,
            "abstract": abstract,
            "content": chunk,
            "entities": entities,
            "sections": main_sections,
            "word_count": len(chunk.split()),
            "character_count": len(chunk)
        }
        documents.append(doc)
    
    # 保存转换后的数据
    with open('d:\\数据挖掘（精简）\\4\\data\\processed_data.json', 'w', encoding='utf-8') as f:
        json.dump(documents, f, ensure_ascii=False, indent=4)
    
    print(f"处理完成，共生成 {len(documents)} 个结构化文档")
    print(f"平均每个文档包含 {sum(len(doc['entities']) for doc in documents) / len(documents):.1f} 个医学实体")
    
    return documents

if __name__ == "__main__":
    docs = convert_medical_data()