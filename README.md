# llama.cpp Turbo

**An experimental fork of [llama.cpp](https://github.com/ggml-org/llama.cpp), built for [TesseractUI](https://methuselas.github.io/TesseractUI_Docs/).** Yes, that is a shameless plug.

The goal is more output from the models you already run, on big cards and on lower-end machines: use the GPU, system memory, SSD and CPU together.

> **This code is experimental and NOT optimized.** It has been tested on one machine: Windows, one RTX 4090, CUDA 13.5. Nothing has been measured on lower-end hardware yet. Expect bugs. If you want a dependable llama.cpp, use [upstream](https://github.com/ggml-org/llama.cpp).

**To the llama.cpp maintainers and contributors: what is ours is yours.** Turbo is a separate project, under the same MIT license. Take anything here that you want to integrate.

## What is different from upstream

Merged with upstream up to commit [`02c61cb39`](https://github.com/ggml-org/llama.cpp/commit/02c61cb39).

**K/V cache bigger than the GPU (CUDA)**
- `--kv-device-limit N` keeps at most N MiB of K/V on each GPU and puts the rest in pinned host memory that the GPU reads directly. The output stays exact.
- `--kv-mapped-limit N` fails the load if that would need more than N MiB of host memory.
- `--kv-staging N` copies the host K/V into a GPU buffer for flash attention, which is much faster than reading it in place.
- Only the K/V cells that the attention selects are copied, for models with sparse attention.
- `--fit` counts the host K/V, so it keeps more of the model on the GPU.
- Fixed: very slow writes of quantized K/V into host memory, and a load failure when all K/V went to the host.
- QSA models (Qwen4): the search index gets GPU memory before the K/V does. It helps only if `--kv-device-limit` has room for both.
- Optional GPU cache for host K/V blocks: set `GGML_CUDA_KV_CACHE_MIB` (size per layer). Off by default.

**Speculative decoding**
- Fixed: on hybrid models (with a running state), n-gram drafts longer than the MTP length made the server save that state and decode again after every miss. This is what makes the file edit numbers below jump. The extra rewind room is reserved only on models that keep one state to roll back (Qwen3.5, Qwen4 and other delta-net models), where it is cheap.

**Vision**
- `MTMD_STREAM_WEIGHTS=1` keeps the image projector off the GPU and streams it. `=mmap` streams it from the model file.

**Speed and tooling**
- CUDA fuses MUL_MAT, SCALE and SILU into one kernel (a small gain, about 1.6% on Qwen4).
- `scripts/build-windows-cuda.ps1` builds for chosen GPU architectures.
- New tests for mapped buffers and K/V placement.

The MoE expert cache (`--moe-cache-mib`) is upstream work, not ours.

## Benchmarks

Upstream and Turbo built from the same base commit ([`9965d267d`](https://github.com/ggml-org/llama.cpp/commit/9965d267d), before the latest merge) with the same compiler, run with the same flags, each prompt once on a fresh server. RTX 4090 (24 GB), 127 GB RAM, q8_0 K/V, one slot. These are single runs: treat differences under about 10% as noise.

### Where Turbo is faster: editing with drafting on

![Editing a file with drafting on](docs/turbo/edit-drafting.svg)

The gain is on the hybrid models (Qwen4, Qwen3.8, Qwen3.5). The other five tie. Drafting here is `--spec-type draft-mtp,ngram-simple` on the Qwen4 and Qwen3.8 MTP models, and `ngram-simple` on the rest, with `--spec-ngram-simple-size-n 6 --spec-ngram-simple-size-m 15`.

### Where it is the same: drafting off

![Writing a story with drafting off](docs/turbo/no-drafting.svg)

### When the context does not fit the card

Upstream runs with its default `--fit`, which moves layers or experts to the CPU. Turbo moves K/V to host memory instead (`--kv-device-limit 1024 --kv-staging 512`).

![Huge context, short chat](docs/turbo/big-short.svg)

![Huge context after a long prompt](docs/turbo/big-long.svg)

**Turbo does not always win here.** Qwen3 Coder 30B replies more slowly than upstream once the context fills, because every token reads the whole K/V over PCIe. Sparse attention (Qwen4) reads only a few blocks, so it wins in both cases. Prompt reading is faster on all four.

The 1 GB cap leaves GPU memory unused. A larger cap helped the reply after the prompt on two of the three models we retried, and not always the short chat, so tune it for your model.

| Model | Measured | Upstream | Turbo, 1 GB cap | Turbo, 5.5-6 GB cap |
| --- | --: | --: | --: | --: |
| Qwen4 35B A3B @ 524K | reply, empty context | 65 | 128 | - |
| Qwen4 35B A3B @ 524K | reply after the prompt | 77 | 107 | - |
| Qwen4 35B A3B @ 524K | reading the prompt | 1020 | 6353 | - |
| Qwen3.8 27B @ 256K | reply, empty context | 10 | 46 | 40 |
| Qwen3.8 27B @ 256K | reply after the prompt | 9.7 | 16 | 24 |
| Qwen3.8 27B @ 256K | reading the prompt | 1208 | 2631 | 2590 |
| Qwen3 Coder 30B @ 256K | reply, empty context | 45 | 134 | 144 |
| Qwen3 Coder 30B @ 256K | reply after the prompt | 44 | 15 | 21 |
| Qwen3 Coder 30B @ 256K | reading the prompt | 614 | 4619 | 3767 |
| Devstral Small 2 24B @ 256K | reply, empty context | 5.4 | 38 | 18 |
| Devstral Small 2 24B @ 256K | reply after the prompt | 3.5 | 7.8 | 6.9 |
| Devstral Small 2 24B @ 256K | reading the prompt | 615 | 2369 | 1494 |

<details>
<summary>All results with everything on the card (upstream / Turbo, tokens per second)</summary>

| Model | No drafting, story | No drafting, edit | Drafting, story | Drafting, edit |
| --- | --: | --: | --: | --: |
| Qwen4 35B A3B | 153 / 152 | 150 / 149 | 158 / 156 | 227 / 486 |
| Qwen3.8 27B | 51 / 49 | 50 / 50 | 78 / 78 | 123 / 294 |
| Qwen3.5 9B | 93 / 94 | 93 / 94 | 94 / 91 | 283 / 521 |
| Qwen3 Coder 30B | 213 / 240 | 228 / 228 | 228 / 239 | 507 / 538 |
| Devstral Small 2 24B | 48 / 48 | 47 / 47 | 48 / 48 | 239 / 241 |
| Gemma 4 26B | 161 / 160 | 155 / 159 | 161 / 160 | 535 / 540 |
| gpt-oss 20B | 236 / 237 | 233 / 237 | 232 / 235 | 466 / 470 |
| Llama 3.1 8B | 98 / 99 | 98 / 98 | 98 / 99 | 462 / 458 |

</details>

The replies were not compared in full. Their openings match between the two builds when everything is on the card, except one drafting run on Qwen4. With a context too big for the card the two builds place the work differently, and several replies are worded differently.

## Not tested yet

- Linux, macOS, AMD and multi-GPU
- The K/V block cache with state save and load, context shift or parallel slots
- The new fused kernel in `test-backend-ops`
- Any machine smaller than a 24 GB RTX 4090

---

Everything below is the upstream llama.cpp README. llama.cpp is the work of [its authors](https://github.com/ggml-org/llama.cpp/blob/master/AUTHORS) under the [MIT license](LICENSE).

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server and client, used by `llama-server`, `llama-cli` and model downloading - MIT License
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT License
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain or MIT-0
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++, used by `llama-server`, `llama service` and the multimodal subsystem - Public domain
- [Cyan4973/xxHash](https://github.com/Cyan4973/xxHash) - Fast non-cryptographic hash algorithm, used by `llama-gguf-hash` - BSD 2-Clause License
- [clibs/sha1](https://github.com/clibs/sha1) - SHA-1 implementation in C, used by `llama-gguf-hash` - Public domain
- [jb55/sha256.c](https://github.com/jb55/sha256.c) - SHA-256 implementation in C, used by `llama-server`, multimodal subsystem and `llama-gguf-hash` - Public domain
- [jb55/rotate-bits.h](https://github.com/jb55/rotate-bits.h) - Single-header bit rotation helpers, used by `sha256.c` - MIT License
- [google/shaderc](https://github.com/google/shaderc) - Shader compilation library, used by Vulkan backend - Apache 2.0 License
