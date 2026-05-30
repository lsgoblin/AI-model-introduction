from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer

model_path = "/mnt/data/models/Qwen-7B-Chat"

questions = [
    "请说出以下两句话区别在哪里？1、冬天：能穿多少穿多少 2、夏天：能穿多少穿多少",
    "请说出以下两句话区别在哪里？单身狗产生的原因有两个，一是谁都看不上，二是谁都看不上",
    "他知道我知道你知道他不知道吗？这句话里，到底谁不知道？"
]

tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    torch_dtype="auto",
    device_map="cpu"
).eval()

streamer = TextStreamer(
    tokenizer,
    skip_prompt=True,
    skip_special_tokens=True
)

for i, question in enumerate(questions, 1):
    print(f"\n===== 问题 {i} =====")
    print(question)
    print("===== Qwen-7B-Chat 回答 =====")

    inputs = tokenizer(question, return_tensors="pt")
    model.generate(
        **inputs,
        streamer=streamer,
        max_new_tokens=258,
        do_sample=False
    )
    print("\n")

