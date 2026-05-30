# 大语言模型部署与中文问答测试对比

本项目为人工智能导论第三次作业材料，主要在 ModelScope 魔搭平台的 DSW CPU 云环境中部署并测试两个开源大语言模型：

- 通义千问 `Qwen-7B-Chat`
- 智谱 `ChatGLM3-6B`

实验围绕中文歧义句、多义表达和复杂指代关系进行问答测试，并对两个模型的输出效果进行横向对比分析。

## 项目结构

```text
AI-model-introduction
├── README.md
├── hw3_学号_姓名.md
├── scripts
│   ├── run_qwen_cpu.py
│   └── run_chatglm3_cpu.py
├── result
│   ├── qwen_results.txt
│   ├── chatglm3_q1_results.txt
│   ├── chatglm3_q2_results.txt
│   └── chatglm3_q3_results.txt
└── screenshot
    ├── 云环境搭建_modelscope界面.png
    ├── 云环境目录结构.png
    ├── 云环境依赖检查.png
    ├── qwen部署.png
    ├── glm_部署截图.png
    ├── qwen_q1.png
    ├── qwen_q2.png
    ├── qwen_q3.png
    ├── 屏幕截图 2026-05-30 182752.png
    └── 屏幕截图 2026-05-30 182701.png
```

## 实验环境

| 项目 | 内容 |
|---|---|
| 平台 | ModelScope / DSW CPU 实例 |
| 工作目录 | `/mnt/workspace` |
| 模型目录 | `/mnt/data/models` |
| Python | 3.11.11 |
| PyTorch | 2.3.1+cpu |
| Transformers | 4.33.3 |
| 推理方式 | Python 脚本加载本地模型，使用 CPU 推理 |

## 模型下载

实验中模型下载到云端 `/mnt/data/models` 目录。

Qwen-7B-Chat：

```bash
cd /mnt/data/models
git clone https://www.modelscope.cn/qwen/Qwen-7B-Chat.git
```

ChatGLM3-6B：

```bash
cd /mnt/data/models
git clone https://www.modelscope.cn/ZhipuAI/chatglm3-6b.git
```

## 运行脚本

运行 Qwen-7B-Chat：

```bash
cd /mnt/workspace
python /mnt/workspace/scripts/run_qwen_cpu.py | tee /mnt/workspace/results/qwen_results.txt
```

运行 ChatGLM3-6B：

```bash
cd /mnt/workspace
python /mnt/workspace/scripts/run_chatglm3_cpu.py | tee /mnt/workspace/results/chatglm3_results.txt
```

实际测试中，由于 CPU 环境生成速度较慢，ChatGLM3-6B 的三个问题也分别保存为：

- `result/chatglm3_q1_results.txt`
- `result/chatglm3_q2_results.txt`
- `result/chatglm3_q3_results.txt`

## 测试问题

本项目使用 3 个中文问答题测试模型表现：

| 编号 | 问题 | 考察能力 |
|---|---|---|
| 问题 1 | 请说出以下两句话区别在哪里？1、冬天：能穿多少穿多少 2、夏天：能穿多少穿多少 | 中文语境和反义表达理解 |
| 问题 2 | 请说出以下两句话区别在哪里？单身狗产生的原因有两个，一是谁都看不上，二是谁都看不上 | 多义句和主客体关系理解 |
| 问题 3 | 他知道我知道你知道他不知道吗？这句话里，到底谁不知道？ | 多重嵌套指代和逻辑推理 |

## 实验结果摘要

### Qwen-7B-Chat

- 问题 1：能够准确解释冬天和夏天语境下“能穿多少穿多少”的相反含义。
- 问题 2：能够尝试区分“看不上别人”和“别人看不上自己”，整体方向较合理。
- 问题 3：出现明显跑题，生成了故事内容，没有直接完成逻辑判断。

### ChatGLM3-6B

- 问题 1：能够识别冬天和夏天的穿衣语境，但“夏天多穿一些”的表述不够准确。
- 问题 2：能够解释两句话的差异，但回答略显冗长。
- 问题 3：能够尝试做结构化逻辑分析，但没有直接给出简洁结论。

## 横向对比

| 对比维度 | Qwen-7B-Chat | ChatGLM3-6B |
|---|---|---|
| 中文歧义理解 | 前两题表现较好 | 能解释，但部分表述不够精确 |
| 复杂逻辑推理 | 第三题明显跑题 | 能分析，但结论不够直接 |
| 输出完整性 | 简单问题较完整，复杂问题不稳定 | 三题均能输出，整体更连续 |
| 回答简洁性 | 前两题较清楚，第三题发散 | 回答偏长，解释较多 |
| CPU 部署运行 | 可成功下载和加载，推理较慢 | 可成功下载和加载，推理较慢 |

## 结论

本次实验成功在 ModelScope DSW CPU 云环境中部署并测试了 Qwen-7B-Chat 和 ChatGLM3-6B 两个模型。实验结果表明，两个模型都能完成基础中文语义理解任务，但在复杂多重指代问题上仍存在不足。

整体来看，Qwen-7B-Chat 在简单中文歧义题上的解释更自然，但复杂问题容易跑题；ChatGLM3-6B 的输出连续性较好，但答案容易偏长，关键结论不够集中。实际使用时，需要根据任务复杂度设计更明确的提示词，并适当限制生成长度。

