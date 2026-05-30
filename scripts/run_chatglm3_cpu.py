from transformers import AutoTokenizer, AutoModel

model_path = "/mnt/data/models/chatglm3-6b"

questions = [
    "请说出以下两句话区别在哪里？1、冬天：能穿多少穿多少 2、夏天：能穿多少穿多少",
    "请说出以下两句话区别在哪里？单身狗产生的原因有两个，一是谁都看不上，二是谁都看不上",
    "他知道我知道你知道他不知道吗？这句话里，到底谁不知道？只回答结论，不要编故事。"
]

tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    trust_remote_code=True
)

model = AutoModel.from_pretrained(
    model_path,
    trust_remote_code=True,
    device_map="cpu"
).eval()

for i, question in enumerate(questions, 1):
    print(f"\n===== 问题 {i} =====")
    print(question)
    print("===== ChatGLM3-6B 回答 =====")

    response, history = model.chat(
        tokenizer,
        question,
        history=[],
        max_length=256,
        do_sample=False,
        temperature=1.0,
        top_p=1.0
    )

    print(response)
    print("\n")