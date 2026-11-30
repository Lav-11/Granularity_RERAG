import json
import time
import requests
from tqdm import tqdm

VLLM_URL = "http://localhost:8000/v1/chat/completions"
MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B-AWQ"

INPUT_PATH = "../../benchmark/TBGA/TBGA_train.txt"
OUTPUT_PATH = "TBGA_train_propositions_ds14b.jsonl"

BATCH_SIZE = 32

def build_prompt(sentences):
    prompt = "Rewrite each sentence as a single atomic biomedical proposition.\n\n"
    for i, s in enumerate(sentences, 1):
        prompt += f"Sentence {i}: {s}\nProposition {i}:\n"
    return prompt

def extract_batch(sentences):
    prompt = build_prompt(sentences)

    r = requests.post(
        VLLM_URL,
        json={
            "model": MODEL,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": 0,
            "max_tokens": 1024
        },
        timeout=180
    )

    text = r.json()["choices"][0]["message"]["content"]

    props = []
    for i in range(1, len(sentences) + 1):
        key = f"Proposition {i}:"
        if key in text:
            part = text.split(key)[1]
            if i < len(sentences):
                part = part.split(f"Proposition {i+1}:")[0]
            props.append(part.strip())
        else:
            props.append("")
    return props

if __name__ == "__main__":
    examples = [json.loads(l) for l in open(INPUT_PATH, "r", encoding="utf-8")]

    print(f"Totale frasi TBGA: {len(examples)}")

    start = time.time()
    with open(OUTPUT_PATH, "w", encoding="utf-8") as out_f:
        for i in tqdm(range(0, len(examples), BATCH_SIZE), ncols=100):
            batch = examples[i:i+BATCH_SIZE]
            sentences = [ex["text"] for ex in batch]
            props = extract_batch(sentences)

            for ex, prop in zip(batch, props):
                out_f.write(json.dumps({
                    "orig_text": ex["text"],
                    "proposition": prop
                }, ensure_ascii=False) + "\n")

    end = time.time()
    print(f"\nTempo totale: {(end-start)/60:.2f} minuti")
