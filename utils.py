import json
import re
import pandas as pd
from langchain_openai import ChatOpenAI

PROMPT_TEMPLATE = """
你是一位数据分析助手。请根据提供的数据信息回答用户问题。

数据概览：
- 数据行数：{row_count}
- 数据列数：{col_count}
- 列名：{columns}
- 数据前5行：
{head}

数据类型信息：
{dtypes}

用户问题：{query}

请按照以下JSON格式返回结果：

1. 对于文字回答：
{{"answer": "你的答案"}}

2. 对于表格：
{{"table": {{"columns": ["列名1", "列名2"], "data": [[值1, 值2], [值3, 值4]]}}}}

3. 对于条形图（第一列是X轴类别，后面列是Y轴数值）：
{{"bar": {{"columns": ["类别", "数值1", "数值2"], "data": [["A", 34, 56], ["B", 21, 78]]}}}}

4. 对于折线图（第一列是X轴，后面列是Y轴）：
{{"line": {{"columns": ["时间", "销售额", "利润"], "data": [["1月", 100, 20], ["2月", 150, 30]]}}}}

5. 对于散点图（第一列是X轴，第二列是Y轴）：
{{"scatter": {{"columns": ["X轴", "Y轴"], "data": [[10, 20], [15, 25], [20, 30]]}}}}

重要：只返回JSON，不要返回其他内容。确保JSON格式正确，使用双引号。
"""


def dataframe_agent(dashscope_api_key, df, query):
    model = ChatOpenAI(
        model="qwen-plus",
        api_key=dashscope_api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature=0
    )
    
    # 准备数据概览信息
    data_info = {
        'row_count': len(df),
        'col_count': len(df.columns),
        'columns': list(df.columns),
        'head': df.head().to_string(),
        'dtypes': df.dtypes.to_string()
    }
    
    # 构建 prompt
    prompt = PROMPT_TEMPLATE.format(
        row_count=data_info['row_count'],
        col_count=data_info['col_count'],
        columns=data_info['columns'],
        head=data_info['head'],
        dtypes=data_info['dtypes'],
        query=query
    )
    
    # 直接调用 LLM
    response = model.invoke(prompt)
    output = response.content
    print(f"LLM output: {output}")
    
    # 尝试解析 JSON
    try:
        response_dict = json.loads(output)
    except json.JSONDecodeError:
        # 尝试提取 JSON 部分
        json_match = re.search(r'\{.*\}', output, re.DOTALL)
        if json_match:
            try:
                response_dict = json.loads(json_match.group())
            except json.JSONDecodeError:
                response_dict = {"answer": output}
        else:
            response_dict = {"answer": output}
    
    return response_dict
