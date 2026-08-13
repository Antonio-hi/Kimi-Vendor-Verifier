import json
import requests
import sys

# 1. 配置请求目标与路径
URL = "http://127.0.0.1:8001/v1/chat/completions"
ANOMALY_LOG_PATH = "/home/lk/Kimi-Vendor-Verifier/logs/anomaly_cases.jsonl"

def main():
    # 2. 读取异常数据
    print(f"正在从 {ANOMALY_LOG_PATH} 读取异常测试数据...")
    with open(ANOMALY_LOG_PATH, "r", encoding="utf-8") as f:
        first_line = f.readline()
        if not first_line:
            print("错误：anomaly_cases.jsonl 文件为空！")
            sys.exit(1)
        anomaly_case = json.loads(first_line)

    messages = anomaly_case["messages"]
    
    # 将 Prompt text 重置为中文
    chinese_text = (
        "考虑以下美国银行的资产负债表。<image 1> 假设有人在美国银行存入了 100 美元。"
        "根据这些数据，货币供应量增加的最小金额是多少？\n"
        "A. 700\nB. 50\nC. 600\nD. 200\nE. 100\nF. 400\nG. 500\nH. 0\nI. 800\nJ. 300\n\n"
        "回答以下选择题。回答的最后一行格式应为：'Answer: LETTER'（不带引号），其中 LETTER 是选项之一。"
    )
    chinese_text = "描述这个图片"

    for item in messages[0]["content"]:
        if item.get("type") == "text":
            item["text"] = chinese_text

    model_name = anomaly_case.get("model", "moonshotai/Kimi-K2.6")
    reason = anomaly_case.get("reason", "unknown")

    print(f"异常案例元信息:")
    print(f" - 事件类型: {anomaly_case.get('event_type')}")
    print(f" - 模型: {model_name}")
    print(f" - 异常原因: {reason}")
    print(f" - 消息体条数: {len(messages)}")

    # --extra-body '{"chat_template_kwargs": {"thinking": true}, "tool_choice": "none"}' \

    # 3. 构造请求 Payload (纯 requests 方式)
    payload = {
        "model": model_name,
        "messages": messages,
        "stream": True,
        "temperature": 1.0,
        "max_tokens": 98304,
        # 1. tool_choice 放在根节点，禁用工具调用填小写字符串 "none"
        "tool_choice": "none",
        # 2. thinking 放在 chat_template_kwargs 字典中，填布尔值 True/False
        "chat_template_kwargs": {"thinking": True},
        # "repetition_penalty": 1.05,  # 重复惩罚系数（>1.0 抑制重复 Token，推荐 1.02 ~ 1.08）
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer EMPTY"
    }

    print("\n==================== 开始流式 API 调用复现 ====================")
    print(f"POST {URL}\n")

    print(json.dumps(payload, ensure_ascii=False, indent=2))

    try:
        response = requests.post(URL, headers=headers, json=payload, stream=True, timeout=120)
        response.raise_for_status()

        reasoning_text = ""
        content_text = ""

        in_reasoning = False
        in_content = False

        # 4. 流式处理 SSE 输出 (data: {...})
        for line in response.iter_lines():
            if not line:
                continue
            decoded_line = line.decode("utf-8").strip()
            
            if decoded_line.startswith("data: "):
                data_str = decoded_line[6:]
                if data_str == "[DONE]":
                    print("\n\n[DONE] 流式响应结束")
                    break

                try:
                    chunk = json.loads(data_str)
                    choices = chunk.get("choices", [])
                    if not choices:
                        continue

                    delta = choices[0].get("delta", {})

                    # 提取思考过程 reasoning_content 与 最终回答 content
                    r_chunk = delta.get("reasoning_content", "")
                    c_chunk = delta.get("content", "")

                    if r_chunk:
                        if not in_reasoning:
                            print("\n--- [思考过程 Reasoning] ---")
                            in_reasoning = True
                        reasoning_text += r_chunk
                        print(r_chunk, end="", flush=True)

                    if c_chunk:
                        if not in_content:
                            print("\n--- [最终回答 Content] ---")
                            in_content = True
                        content_text += c_chunk
                        print(c_chunk, end="", flush=True)

                except json.JSONDecodeError:
                    print(f"\n[JSON 解析错误]: {decoded_line}")

        print("\n==================== 统计结果 ====================")
        print(f"思考长度 (Reasoning Length): {len(reasoning_text)}")
        print(f"回答长度 (Content Length): {len(content_text)}")
        print(f"回答中感叹号 '!' 数量: {content_text.count('!')}")
        if content_text.strip() == "!" * len(content_text.strip()):
            print("❌ 复现成功: 输出全为感叹号！")
        else:
            print("信息: 输出内容非纯感叹号")

    except requests.exceptions.RequestException as e:
        print(f"\n[API 请求失败]: {e}")

if __name__ == "__main__":
    main()
