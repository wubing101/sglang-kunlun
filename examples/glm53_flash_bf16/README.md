# GLM-5.3-Flash-BF16 · V0 · batch support

Baseline with per-request page tables and KPool selection. The preceding V0 commit contains the original single-request implementation. The service limits here describe a configuration, not a guarantee of capacity.

## Source identity

The plugin base is `e23c3776c1cba869d0fec7566851ac5c987654da`. The serving engine is SGLang
v0.5.23 (`297e54f`). The source hashes in [plugin.sha256](plugin.sha256)
cover the 8 plugin files used by this configuration. Run these commands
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
| --chunked-prefill-size | 2048 |
| --max-prefill-tokens | 2048 |
| --max-total-tokens | 40960 |
| --max-running-requests | 16 |
| --max-mamba-cache-size | 32 |
| --mem-fraction-static | 0.88 |

Use these overrides with the corresponding Kunlun runtime environment.

~~~sh
export SGLANG_PLATFORM=kunlun SGLANG_USE_XPU=1
export SGLANG_DSA_FUSE_TOPK=1 SGLANG_KUNLUN_BF16_KPOOL=1
export SGLANG_OPT_USE_TILELANG_MHC_PRE=0 SGLANG_OPT_USE_TILELANG_MHC_POST=0
export SGLANG_OPT_USE_DEEPGEMM_HC_PRENORM=0 SGLANG_DISABLE_DSA_INDEXER_FUSION=1
export SGLANG_KUNLUN_GLM_MHC=0 SGLANG_KUNLUN_INCREMENTAL_KPOOL=0
~~~

Leave the speculative decoding options unset. No draft model is needed.
