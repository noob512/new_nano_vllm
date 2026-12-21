from nanovllm.config import Config
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.models.qwen3_moe import Qwen3MoeForCausalLM


def build_model(config: Config):
    hf = config.hf_config
    if hf.model_type == "qwen3_moe":
        return Qwen3MoeForCausalLM(hf, config.expert_parallel_size, config.moe_backend)
    return Qwen3ForCausalLM(hf)