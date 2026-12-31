# GLM-5.3-Flash-BF16 · V2 · d15 with DFlash2

Experimental single-request DFlash2 verification at width eight. This snapshot restores the actual d15 plugin set. It shares ordinary decode work with V1 but does not retain all later g21 or multi-request changes. The verified prefix limit is 2,040 tokens including already generated history. The target context setting alone does not extend this limit.

## Source identity

The plugin base is `e23c3776c1cba869d0fec7566851ac5c987654da`. The serving engine is SGLang
v0.5.23 (`297e54f`). The source hashes in [plugin.sha256](plugin.sha256)
cover the 9 plugin files used by this configuration. Run these commands
from the repository root before packaging, and verify the same manifest
against the files mounted in the serving container.

~~~sh
git rev-parse HEAD
git status --short
shasum -a 256 -c examples/glm53_flash_bf16/plugin.sha256
~~~

Record the commit, exact tag if available, local modifications, image digest
and runtime settings together. A matching source manifest does not verify
device execution, model weights or output quality.

## Serving profile

Use a compatible Kunlun P800 environment, TP8, BF16 weights and BF16 KV
cache, DSA attention and page size 64. The historical target context was
32,768 tokens. Disable radix caching, overlap scheduling, custom all-reduce,
shared expert fusion and the engine's prefill and decode graph backends.
Per-layer replay inside the plugin is separate from those engine backends.

| Engine option | Value |
| --- | ---: |
| --chunked-prefill-size | 4096 |
| --max-prefill-tokens | 4096 |
| --max-total-tokens | 40960 |
| --max-running-requests | 1 |
| --max-mamba-cache-size | 8 |
| --mem-fraction-static | 0.88 |

Use these overrides with the corresponding Kunlun runtime environment.

~~~sh
export SGLANG_PLATFORM=kunlun SGLANG_USE_XPU=1
export SGLANG_DSA_FUSE_TOPK=1 SGLANG_KUNLUN_BF16_KPOOL=1
export SGLANG_OPT_USE_TILELANG_MHC_PRE=0 SGLANG_OPT_USE_TILELANG_MHC_POST=0
export SGLANG_OPT_USE_DEEPGEMM_HC_PRENORM=0 SGLANG_DISABLE_DSA_INDEXER_FUSION=1
export SGLANG_KUNLUN_GLM_MHC=1 SGLANG_KUNLUN_INCREMENTAL_KPOOL=1
~~~

## XPU kernels

The source files are included. Use the Kunlun XTDK compiler in a compatible
Linux x86-64 build environment with the XPU runtime headers and libraries.
Set XTDK_ROOT and XPU_ROOT if they differ from /xtdk and /usr/local/xpu.
Choose a fresh output directory outside this checkout.

~~~sh
bash examples/glm53_flash_bf16/build.sh "$OUTPUT_DIR"
~~~

Mount the libraries read-only at the paths below. Record rebuilt hashes and
validate numerical behavior before use. Historical library digests identify
the reference builds, which can differ across compiler or runtime versions.

| Source | Container path | Historical binary SHA-256 |
| --- | --- | --- |
| sink_batch.xpu | /models/night_sink.so | eace73817e4a5ab3b6d336170ac1172b0f749fea1605976748703fe3483dc50e |
| sink_eight.xpu | /models/night_eight.so | f7f0f34a4edf4ea9b596461005e084e79c60abd9a493d91ec4769546e8386ca1 |

Fused mHC may change token choices relative to V0. Check deterministic
outputs and request isolation independently of throughput.

## DFlash2

Supply a compatible draft model at /models/draft. The target and draft
weights are external. Add these options only for this experiment.

~~~text
--speculative-algorithm DFLASH
--speculative-draft-model-path /models/draft
--speculative-draft-attention-backend kunlun
--speculative-num-draft-tokens 8
~~~

The packed target path uses the batch entry point in night_sink.so.
The separate eight-row source is included to reproduce the original
artifact set. Constrain verification to the tested short-context range.
