"""Fixed, shared scientific settings; importing this module needs only Python."""

PROTOCOL = "dreamnav-static-ptq-qat-20261214-v1"
ARMS = ("fp32", "static_ptq", "qat_int8")
VARIANT = "conditional"
DEFAULTS = {
    "calibration_samples": 8192, "qat_samples": 32768, "diagnostic_samples": 2048,
    "qat_updates": 2000, "qat_batch": 256, "qat_lr": 1e-4,
    "qat_freeze_observers_at": 1500, "qat_clip_grad_norm": 1.0,
    "qat_checkpoint_every": 100, "sample_seed": 1460000,
    "benchmark_repeats": 300, "benchmark_warmup": 50,
    "courses": 50, "course_start": 1460000, "max_steps": 600,
    "torch_threads": 1,
}
