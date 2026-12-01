import os
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    # 将路径中的 "~" 展开为用户主目录，得到模型所在的完整路径
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    
    # 加载与模型配套的分词器（tokenizer），用于将文本转换为模型可接受的 token 序列
    tokenizer = AutoTokenizer.from_pretrained(path)
    
    # 初始化 nanovllm 的 LLM 引擎
    # enforce_eager=True: 强制使用 eager 模式而非 CUDA graph，通常用于调试或避免显存问题
    # tensor_parallel_size=1: 单卡推理，不进行张量并行
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    # 设置采样参数：温度 0.6 控制随机性；最大生成 token 数为 256
    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    
    # 待推理的原始用户输入
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
    ]
    
    # 将原始输入转换为模型所需的对话模板格式
    # apply_chat_template 将单条用户消息包装为聊天格式，并添加生成提示标记（如 "<|im_start|>assistant\n"）
    # tokenize=False 表示返回字符串而不是 token id
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    
    # 执行批量生成，传入构造好的对话模板文本
    outputs = llm.generate(prompts, sampling_params)

    # 逐一打印提示和模型生成的补全文本
    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")           # 打印原始提示（带引号以显示特殊字符）
        print(f"Completion: {output['text']!r}")  # 打印生成的文本


if __name__ == "__main__":
    main()