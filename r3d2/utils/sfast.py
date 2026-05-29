
import torch    


def optimize_pipe(pipe):
    # General torch settings for speed
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    # General pipeline settings for speed
    pipe.unet.to(memory_format=torch.channels_last)
    pipe.vae.to(memory_format=torch.channels_last)
    pipe.set_progress_bar_config(disable=True)

    return compile_pipe(pipe)


def compile_pipe(pipe):
    try:
        from sfast.compilers.diffusion_pipeline_compiler import CompilationConfig, compile
    except ImportError:
        print("sfast not installed, skipping compilation")
        return pipe

    config = CompilationConfig.Default()

    # When GPU VRAM is insufficient or the architecture is too old, Triton might be slow.
    # Disable Triton if you encounter this problem.
    try:
        import triton

        config.enable_triton = True
        print("Triton installed, enable")
    except ImportError:
        print("Triton not installed, skip")
    # NOTE:
    # CUDA Graph is suggested for small batch sizes and small resolutions to reduce CPU overhead.
    # My implementation can handle dynamic shape with increased need for GPU memory.
    # But when your GPU VRAM is insufficient or the image resolution is high,
    # CUDA Graph could cause less efficient VRAM utilization and slow down the inference,
    # especially when on Windows or WSL which has the "shared VRAM" mechanism.
    # If you meet problems related to it, you should disable it.
    config.enable_cuda_graph = True

    config.enable_jit = True
    config.enable_jit_freeze = True
    config.trace_scheduler = True
    config.enable_cnn_optimization = True
    config.preserve_parameters = True
    config.prefer_lowp_gemm = True
    config.enable_fused_linear_geglu = True

    return compile(pipe, config)
