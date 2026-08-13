import json
import requests
import base64
import io
import os
from PIL import Image

SAVE_DIR = "/home/lk/tmp_0811"
os.makedirs(SAVE_DIR, exist_ok=True)

URL = "http://127.0.0.1:8001/v1/chat/completions"
headers = {"Content-Type": "application/json", "Authorization": "Bearer EMPTY"}

def user_padding_rule(img, min_side=128, max_aspect=2.0):
    w, h = img.size
    target_w, target_h = w, h
    if target_w < min_side: target_w = min_side
    if target_h < min_side: target_h = min_side
    
    if target_w / target_h > max_aspect:
        target_h = int(target_w / max_aspect)
    elif target_h / target_w > max_aspect:
        target_w = int(target_h / max_aspect)
        
    canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
    left = (target_w - w) // 2
    top = (target_h - h) // 2
    canvas.paste(img, (left, top))
    return canvas

def main():
    with open("/home/lk/anomaly_cases.jsonl", "r", encoding="utf-8") as f:
        records = [json.loads(line.strip()) for line in f if line.strip()]

    print(f"=== 保存加工前后图片到 {SAVE_DIR} 并测试全量回答质量 ===\n")

    for idx, rec in enumerate(records, 1):
        messages = rec["messages"]
        prompt_text = ""
        for c_item in messages[0]["content"]:
            if isinstance(c_item, dict) and c_item.get("type") == "text":
                prompt_text = c_item.get("text", "")
                break
                
        url = messages[0]["content"][0]["image_url"]["url"]
        b64 = url.split("base64,")[1]
        orig_img = Image.open(io.BytesIO(base64.b64decode(b64)))
        ow, oh = orig_img.size
        
        # 保存原始图片
        orig_file = os.path.join(SAVE_DIR, f"case{idx}_orig_{ow}x{oh}.jpg")
        orig_img.save(orig_file)
        
        # 填充处理
        padded_img = user_padding_rule(orig_img)
        pw, ph = padded_img.size
        padded_file = os.path.join(SAVE_DIR, f"case{idx}_padded_{pw}x{ph}.jpg")
        padded_img.save(padded_file)
        
        # 构造请求
        buf = io.BytesIO()
        padded_img.save(buf, format="JPEG")
        padded_b64 = f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"
        
        msg_padded = json.loads(json.dumps(messages))
        msg_padded[0]["content"][0]["image_url"]["url"] = padded_b64
        
        print(f"==================== 案例 #{idx} ====================")
        print(f"原图: {orig_file} ({ow}x{oh})")
        print(f"Padding后: {padded_file} ({pw}x{ph})")
        print(f"提示词: {repr(prompt_text[:60])}")
        
        for think_mode in [True, False]:
            mode_name = "思考模式 (Thinking)" if think_mode else "非思考模式 (Instant)"
            payload = {
                "model": "moonshotai/Kimi-K2.6",
                "messages": msg_padded,
                "stream": True,
                "temperature": 1.0 if think_mode else 0.6,
                "max_tokens": 256,
                "tool_choice": "none",
                "chat_template_kwargs": {"thinking": think_mode}
            }
            
            try:
                res = requests.post(URL, headers=headers, json=payload, stream=True, timeout=60)
                reasoning = ""
                content = ""
                for line in res.iter_lines():
                    if line and line.decode("utf-8").startswith("data: "):
                        ds = line.decode("utf-8")[6:]
                        if ds == "[DONE]": break
                        ck = json.loads(ds)
                        delta = ck["choices"][0]["delta"]
                        reasoning += delta.get("reasoning_content") or ""
                        content += delta.get("content") or ""
                
                total_text = reasoning + content
                is_excl = total_text.startswith("!") or total_text.count("!") > 10
                
                print(f"\n  [{mode_name}]")
                print(f"   - 是否爆感叹号: {'是(异常)' if is_excl else '否(正常)'}")
                if reasoning:
                    print(f"   - 思考过程: {repr(reasoning[:120])}")
                if content:
                    print(f"   - 最终回答: {repr(content[:120])}")
            except Exception as e:
                print(f"   - [{mode_name}] 请求失败/超时: {e}")
        print("\n")

if __name__ == "__main__":
    main()
