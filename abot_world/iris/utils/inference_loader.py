"""Construct the standalone streaming model, without application services."""
import torch
from abot_world.iris.config import load_iris_config
from abot_world.iris.pipeline.causal_inference import CausalInferencePipeline
from abot_world.iris.utils.misc import set_seed
from abot_world.iris.utils.memory import DynamicSwapInstaller
from abot_world.iris.utils.runtime_memory import validate_quantization_device
from abot_world.iris.utils.wan_wrapper import create_vae_from_config
from abot_world.iris.wan.modules.helios_kernels import replace_all_norms_with_flash_norms, replace_rope_with_flash_rope


def cast_image_models_to_bf16(pipeline):
    """Cast VAE and the Wan image encoder to BF16 without touching the generator.

    pipeline.to(dtype=bfloat16) is unsafe after FP8 quantization because it
    unpacks the packed generator weights and can refill a 16 GB card. The
    official non-FP8 path still expects BF16 image models: encode_to_latent
    is always fed BF16 pixels, and float32 biases raise
    "Input type (c10::BFloat16) and bias type (float) should be the same".
    """
    for name in ("vae", "encoder"):
        module = getattr(pipeline, name, None)
        if module is None:
            continue
        module.to(dtype=torch.bfloat16)
        try:
            dtype = next(module.parameters()).dtype
        except StopIteration:
            dtype = "no-params"
        print(f"[INIT] Cast {name} to bfloat16 (param dtype={dtype})", flush=True)


def build_pipeline(config, device):
    from abot_world.iris.utils.memory import release_cpu_memory
    from abot_world.iris.utils import loading_progress

    loading_progress.begin_stage("decoder", f"Decoder type: {getattr(config, 'vae_type', 'default')}")
    vae = create_vae_from_config(config)
    if getattr(device, "type", None) == "cuda" and vae is not None:
        print(f"[INIT] Moving decoder/VAE to {device} before loading the generator", flush=True)
        vae.to(device)
        release_cpu_memory("after decoder/VAE load")
    pipeline = CausalInferencePipeline(config, device=device, vae=vae)
    loading_progress.begin_stage("finalize", "Switching on speed-ups (fast attention / normalization kernels)")
    replace_all_norms_with_flash_norms(pipeline.generator.model)
    replace_rope_with_flash_rope()
    # Avoid pipeline.to(dtype=bfloat16) after FP8: that would unpack the
    # quantized weights back to BF16 and refill the 16 GB card. Still cast
    # the image VAE/encoder to BF16 so encode_to_latent matches its inputs.
    if not bool(getattr(config, "use_fp8_gemm", False)):
        pipeline = pipeline.to(dtype=torch.bfloat16)
    else:
        cast_image_models_to_bf16(pipeline)
    release_cpu_memory("after pipeline build")
    return pipeline


def load_streaming_model(config_path):
    config = load_iris_config(config_path)
    device = torch.device('cuda')
    validate_quantization_device(config, device)
    set_seed(int(config.get('seed', 42)))
    checkpoint = config.get('inference_checkpoint')
    if checkpoint:
        config.model_kwargs.inference_checkpoint = checkpoint
        config.model_kwargs.inference_use_ema = bool(config.get('inference_use_ema', False))
    pipeline = build_pipeline(config, device)
    DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
    pipeline.generator.to(device=device)
    pipeline.vae.to(device=device)
    # FP8 is applied on CPU in CausalInferencePipeline when use_fp8_gemm is set.
    pipeline.eval().requires_grad_(False)
    return pipeline, config, device
