# Gemma-4-31B-IT NVFP4 on GB10

This repository is a reproducibility pack for a confirmed working NVFP4 run of NVIDIA Gemma-4-31B-IT-NVFP4 on NVIDIA GB10 / Blackwell SM121 with vLLM.

Credit: @mr-r0b0t on X — r0b0tlab.

## Headline result

- Runtime: vLLM 0.21.0
- Quantization: NVIDIA ModelOpt NVFP4
- Native FP4 GEMM path: `FlashInferCutlassNvFp4LinearKernel`
- Attention backend: Triton attention, forced by vLLM because Gemma4 has heterogeneous head dimensions
- Correctness smoke: 4/4
- Single long decode: 261 tokens, 37.56s, 6.95 tok/s

Concurrency ramp:
- c1: 68 tokens, 9.89s, 6.88 tok/s, errors=0
- c2: 136 tokens, 10.62s, 12.80 tok/s, errors=0
- c4: 272 tokens, 9.84s, 27.64 tok/s, errors=0
- c8: 544 tokens, 10.03s, 54.25 tok/s, errors=0

## Reproduce

Download the model separately. Do not commit weights into this repository.

```bash
export MODEL=/path/to/Gemma-4-31B-IT-NVFP4
export VLLM=vllm
./scripts/launch_vllm_native_nvfp4.sh
```

Then run:

```bash
python3 scripts/smoke_and_ramp.py
```

## Confirmed GB10 launch profile

```text
--quantization modelopt
--language-model-only
--max-model-len 8192
--max-num-seqs 8
--max-num-batched-tokens 8192
--kv-cache-dtype fp8
--gpu-memory-utilization 0.72
```

## Backend notes

Gemma4-31B-IT uses ModelOpt NVFP4 and vLLM selected the native FlashInfer/CUTLASS FP4 GEMM kernel. vLLM forced Triton attention because Gemma4 has heterogeneous head dimensions (`head_dim=256`, `global_head_dim=512`); this does not invalidate the NVFP4 GEMM confirmation.

See `evidence/startup_markers.txt` for selected startup markers.

## Files

- `scripts/launch_vllm_native_nvfp4.sh`
- `scripts/smoke_and_ramp.py`
- `results/smoke_and_ramp.json`
- `evidence/startup_markers.txt`

## License

Scripts and documentation: MIT. Model weights are not redistributed here; follow upstream model license.
