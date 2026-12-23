import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.scheduler_output import get_scheduled_starts


class LLMEngine:

    def __init__(self, model, **kwargs):
        # 延迟导入 ModelRunner，避免在模块导入时产生循环依赖或过早初始化 CUDA 上下文
        from nanovllm.engine.model_runner import ModelRunner

        # ==================== 1. 解析并构建配置对象 ====================
        # 使用 dataclasses.fields 获取 Config 类中所有允许在 __init__ 中传入的参数名集合
        config_fields = {field.name for field in fields(Config) if field.init}
        # 从传入的 kwargs 中过滤出属于 Config 的有效配置项（忽略无关的额外参数）
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        # 实例化全局配置对象，传入模型路径/名称及过滤后的配置参数
        config = Config(model, **config_kwargs)

        # ==================== 2. 全局状态设置 ====================
        # 将 KV Cache 的块大小（PagedAttention 的核心概念）设置为 Sequence 类的类属性
        # 这样所有生成序列实例都能共享统一的块大小来计算和分配显存块
        Sequence.block_size = config.kvcache_block_size

        # ==================== 3. 初始化张量并行（TP）工作进程 ====================
        self.ps = []      # 用于保存所有子进程（Worker）对象，方便后续管理和回收
        self.events = []  # 用于保存进程间同步事件（Event），主进程借此通知子进程执行任务

        # 显式使用 "spawn" 模式创建多进程上下文
        # 注意：在 PyTorch/CUDA 环境下必须使用 "spawn" 而非默认的 "fork"，否则会导致 CUDA 上下文报错或死锁
        ctx = mp.get_context("spawn")

        # 如果 tensor_parallel_size > 1，则启动 rank 1 到 rank (N-1) 的子进程
        # （主进程本身将作为 rank 0 运行，所以循环从 1 开始）
        for i in range(1, config.tensor_parallel_size):
            # 创建一个跨进程同步事件，用于主进程（rank 0）唤醒/同步当前子进程（rank i）
            event = ctx.Event()
            # 创建子进程，目标函数是 ModelRunner，传入配置、当前进程的 rank(i) 以及对应的同步事件
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            # 启动子进程
            process.start()
            # 保存进程句柄和事件句柄，供后续调度和退出时使用
            self.ps.append(process)
            self.events.append(event)

        # ==================== 4. 初始化主进程模型执行器 ====================
        # 在当前主进程中初始化 rank 0 的 ModelRunner
        # 注意：rank 0 接收的是整个 self.events 列表，因为它需要作为“总指挥”向所有子进程广播同步信号
        self.model_runner = ModelRunner(config, 0, self.events)

        # ==================== 5. 加载分词器与补全结束符配置 ====================
        # 从 HuggingFace 加载快速分词器（use_fast=True 基于 Rust 实现，分词速度更快）
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        # 将分词器的 EOS (End-Of-Sequence) token ID 写入配置中，供调度器和模型判断生成是否结束
        config.eos = self.tokenizer.eos_token_id

        # ==================== 6. 初始化请求调度器 ====================
        # 创建调度器（Scheduler），负责管理请求队列、Continuous Batching（连续批处理）及 KV Cache 块分配
        self.scheduler = Scheduler(config)

        # ==================== 7. 注册进程退出清理钩子 ====================
        # 注册 atexit 回调：当 Python 解释器正常退出时，自动调用 self.exit()
        # 通常用于优雅地终止 self.ps 中的子进程、释放分布式通信组和清理显存资源
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        # ==================== 1. 生成单步调度计划 ====================
        # 调用调度器决定当前步（Step）要运行哪些请求、每个请求分别计算多少个 token，
        # 以及分配/更新对应的 KV Cache 块
        plan = self.scheduler.schedule()
        # 获取本步每个被调度请求的起始 token 位置索引（即在完整序列中的偏移量，用于位置编码等）
        starts = get_scheduled_starts(plan)

        # ==================== 2. 统计 Prefill 与 Decode token 数量 ====================
        # 初始化本步的 Decode（解码）token 计数器
        num_decode_tokens = 0
        # 遍历调度计划中所有被选中的请求及其本步分配的计算长度 q_len
        for req_id, q_len in plan.num_scheduled_tokens.items():
            # 从调度器中获取该请求对应的 Sequence 对象
            seq = self.scheduler.requests[req_id]
            # 获取该请求本步计算的起始位置索引
            start = starts[req_id]

            # 精确判定当前请求在本步是否属于标准的 Decode（自回归单步解码）阶段：
            # 1. q_len == 1：本步只计算 1 个 token
            # 2. start >= seq.num_prompt_tokens：已经完成了全部 Prompt 的预填充，进入生成阶段
            # 3. start + q_len == len(seq)：计算位置正好位于当前序列的末尾（最新生成的 token）
            if (
                q_len == 1
                and start >= seq.num_prompt_tokens
                and start + q_len == len(seq)
            ):
                num_decode_tokens += q_len

        # 总调度 token 数减去 Decode token 数，剩余的即为本步的 Prefill（预填充）token 数
        # （包括完整 Prefill 和 Chunked Prefill 分块预填充的片段）
        num_prefill_tokens = plan.total_num_scheduled_tokens - num_decode_tokens

        # ==================== 3. 调用模型执行器进行前向计算 ====================
        # 通过 call("execute_model", plan) 触发模型前向传播
        # 在多卡张量并行（TP）下，rank 0 会通过 SharedMemory/Event 同步通知其他子进程协同计算
        model_output = self.model_runner.call("execute_model", plan)
        # 断言返回值非空：在分布式架构下，引擎主进程只消费 rank 0 返回的采样结果
        assert model_output is not None  # Engine consumes rank 0 output.

        # ==================== 4. 更新调度器状态并收集完成结果 ====================
        # 将本步模型采样出的新 token 写回对应序列，更新已计算 token 数，
        # 释放已完成请求的 KV Cache 块，并提取出本步刚结束的请求输出列表
        outputs = self.scheduler.update_from_output(plan, model_output)

        # 返回本步完成的输出以及 Prefill/Decode 统计数，供上层 generate() 统计吞吐量和进度
        return outputs, num_prefill_tokens, num_decode_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        # ==================== 1. 初始化进度条与参数标准化 ====================
        # 创建 tqdm 进度条，总数为输入 prompt 的数量
        # dynamic_ncols=True 会根据终端窗口宽度自动调整进度条长度
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)

        # 如果只传入了单个 SamplingParams 对象，则广播（复制）成与 prompts 等长的列表
        # 确保后续每个 prompt 都能一一对应到自己的采样参数
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)

        # ==================== 2. 注册所有请求到调度队列 ====================
        # 遍历所有 prompt 及其对应的采样参数，调用 add_request 提交给引擎（通常会分词并加入等待队列）
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)

        # 用于暂存已完成生成的请求结果，结构为 {seq_id: 生成的 token_ids 列表}
        # 使用字典是因为连续批处理（Continuous Batching）中，短序列会比长序列先完成，完成顺序是乱序的
        outputs = {}

        # ==================== 3. 主推理循环（驱动 Continuous Batching） ====================
        # 只要调度器中还有未完成的请求（等待队列或运行队列非空），就持续循环
        while not self.is_finished():
            # 记录当前推理步（Step）开始的高精度时间戳
            t = perf_counter()

            # 执行一次引擎前向调度与计算
            # 返回值：
            # - output: 本步刚生成完毕的序列列表，格式为 [(seq_id, token_ids), ...]
            # - prefill_tokens: 本步处理的 Prefill（预填充）token 总数
            # - decode_tokens: 本步处理的 Decode（解码）token 总数
            output, prefill_tokens, decode_tokens = self.step()

            # 计算本步耗时（秒）
            elapsed = perf_counter() - t

            # 计算当前步的 Prefill 和 Decode 瞬时吞吐量（tokens per second）
            prefill_throughput = prefill_tokens / elapsed
            decode_throughput = decode_tokens / elapsed

            # 在 tqdm 进度条右侧实时更新当前步的吞吐量指标
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })

            # 收集本步已完成生成的序列，存入 outputs 字典，并推进进度条
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)

        # 所有请求处理完毕，关闭进度条
        pbar.close()

        # ==================== 4. 结果重排与文本解码 ====================
        # 按照 seq_id 从小到大排序，将乱序完成的输出恢复为与输入 prompts 一致的顺序
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]

        # 将每条结果的 token_ids 列表通过分词器解码为人类可读的字符串，
        # 最终封装成包含 "text" 和 "token_ids" 的字典列表返回
        # （注：函数签名标注为 -> list[str]，但实际返回的是 list[dict]，属于代码中常见的类型标注滞后）
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]

        return outputs
