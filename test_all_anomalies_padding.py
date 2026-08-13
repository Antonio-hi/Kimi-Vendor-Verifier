import json
import requests
import base64
import io
from PIL import Image

URL = "http://127.0.0.1:8001/v1/chat/completions"
headers = {"Content-Type": "application/json", "Authorization": "Bearer EMPTY"}

def user_padding_rule(img, min_side=128, max_aspect=2.0):
    w, h = img.size
    aspect = w / h if w > h else h / w
    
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

    print("=== 全量 7 条异常案例【优化版 纯黑Padding 规则】思考/非思考全检测 ===\n")

    for idx, rec in enumerate(records, 1):
        messages = rec["messages"]
        url = messages[0]["content"][0]["image_url"]["url"]
        b64 = url.split("base64,")[1]
        orig_img = Image.open(io.BytesIO(base64.b64decode(b64)))
        
        padded_img = user_padding_rule(orig_img)
        buf = io.BytesIO()
        padded_img.save(buf, format="JPEG")
        padded_b64 = f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"
        
        msg_padded = json.loads(json.dumps(messages))
        msg_padded[0]["content"][0]["image_url"]["url"] = padded_b64
        
        for think_mode in [True, False]:
            mode_name = "思考" if think_mode else "非思考"
            payload = {
                "model": "moonshotai/Kimi-K2.6",
                "messages": msg_padded,
                "stream": True,
                "temperature": 1.0 if think_mode else 0.6,
                "max_tokens": 64,
                "tool_choice": "none",
                "chat_template_kwargs": {"thinking": think_mode}
            }
            try:
                res = requests.post(URL, headers=headers, json=payload, stream=True, timeout=30)
                text = ""
                for line in res.iter_lines():
                    if line and line.decode("utf-8").startswith("data: "):
                        ds = line.decode("utf-8")[6:]
                        if ds == "[DONE]": break
                        ck = json.loads(ds)
                        delta = ck["choices"][0]["delta"]
                        text += (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                is_excl = text.startswith("!") or text.count("!") > 10
                status = "❌ 爆感叹号" if is_excl else "✅ 正常"
                print(f"记录 #{idx} ({orig_img.size[0]}x{orig_img.size[1]} -> {padded_img.size[0]}x{padded_img.size[1]}) | {mode_name}模式 -> {status} | 输出: {repr(text[:35])}")
            except Exception as e:
                print(f"记录 #{idx} ({orig_img.size[0]}x{orig_img.size[1]}) | {mode_name}模式 -> 超时/异常: {e}")
        print("-" * 80)

if __name__ == "__main__":
    main()
