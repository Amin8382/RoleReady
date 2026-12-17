# Mission 004 — Model benchmarking and fine-tuning readiness

## Recovery on 16 December 2026

The primary RoleReady checkout was on `feat/amin-five-model-runtime` at `d92b98bd797f6acca3e1cb88bef088880adb76d8`. Its upstream tracking ref and the live remote agreed. Existing work included a package-discovery change, a candidate audit, a preparation module, pilot config and tests. The unrelated nested checkout under `ai/RoleReady` was excluded.

Both `ai/outputs/ablation/run-001/summary.json` and `completion.json` report 288/288 terminal sets, 278 structurally valid, 10 failures and 321 requests. Human review is pending. The completion receipt refers to parent MLflow run `0e43bdc7706e4f09b6ad4434d2dafe30` and 288 distinct case IDs, all present in local MLflow SQLite. The database had 300 finished generation runs, 258 SFT-data runs, one retrieval run, one fine-tuning preparation run and zero default runs. The preparation run logged a configuration check. It produced no trained model.

DVC status reported all data and pipelines up to date. The raw collection and retrieval runs have DVC pointers. The corpus and index are outputs in `dvc.lock`. The personalized-v1 directory pointer is `c63535e942583a1df0b83ebb7acf5e37.dir`, 1,135 files and 13,704,165 bytes. SFT completion links to MLflow run `e9285eaf89c94420939d23977fe28e42`. Individual terminal records comprise 248 structural passes, eight rejects and zero interruptions in 307 model requests. Both reviewer ledgers contain 256 pending rows. There are zero human-approved targets and no approved release. Project-family splits comprise 192 train, 32 validation and 32 test scenarios.

At recovery the RTX 4080 Laptop had 12,282 MiB total VRAM and 2,237 MiB in use under WDDM, driver 610.62. C: had 44.25 GiB free. Windows registered Python 3.11, 3.12 and 3.14. The AI runtime is `ai/.venv311` (3.11), alongside a 3.14 venv and isolated CI, MLflow and DVC environments. Ollama listed the RoleReady 8K model (27af9727272c), qwen3.5:4b-q4_K_M (d8b0f5e9760c) and llama3.2:1b (baf6a787fdff). Project HF cache entries covered BGE, Kokoro and faster-whisper. The user HF cache also contained MiniLM and a cross-encoder. The audited Ash files were metadata only. Neither Ash nor the official Qwen3.5 Transformers training weights were in the inspected caches.

## Candidate audit

The live Hub API and the saved November metadata agreed on `ash256/qwen3-4b-question-gen` revision `8510992f9ad16d70e852338fb22aac56b73136e8`. Its publisher identifies `Qwen/Qwen3-4B-Instruct-2507` as the parent and describes LoRA with GRPO reinforcement learning for technical screening questions. The card gives no training dataset identifier, source rights, reward function, split policy, base commit, optimizer settings or independent held-out scores. Benchmark overlap with its training data is unknown. [Pinned model card](https://huggingface.co/ash256/qwen3-4b-question-gen/blob/8510992f9ad16d70e852338fb22aac56b73136e8/README.md)

The repository declares Apache-2.0. Redistribution entails license, notice and modification-marking obligations as applicable. There is no separately listed LICENSE or dataset grant. Files include two BF16 safetensors shards, their index, generation and architecture configs, BPE vocabulary/merges, fast tokenizer JSON, token maps and a Jinja chat template. Transformers loaded the pinned config and Qwen2Tokenizer locally. A synthetic two-turn fixture encoded to 20 tokens with the expected generation header. The template uses ChatML turn delimiters and appends an assistant header for generation. The shipped weights represent the full causal language model. Reusing the original trainer's LoRA adapter independently would require an adapter artifact. [File tree](https://huggingface.co/ash256/qwen3-4b-question-gen/tree/8510992f9ad16d70e852338fb22aac56b73136e8) · [License terms](https://www.apache.org/licenses/LICENSE-2.0)

The candidate is Qwen3ForCausalLM with 36 full-attention layers, hidden size 2,560, 32 query heads, eight KV heads, vocabulary 151,936 and configured context 8,192. Its 4,022,468,096 BF16 parameters require 7.49 GiB for weights alone. At 8,192 tokens, a batch-one BF16 KV cache adds about 1.125 GiB (two tensors × 36 layers × 8 heads × 128 head dimensions). Runtime buffers, allocator overhead and display use further reduce headroom. The original Qwen3.5-4B is a different conditional-generation architecture with a hybrid text stack and vision tower. A comparison can select a better deployed system. It cannot isolate the effect of GRPO or fine-tuning. [Candidate config](https://huggingface.co/ash256/qwen3-4b-question-gen/blob/8510992f9ad16d70e852338fb22aac56b73136e8/config.json)

Transformers advertises AutoModelForCausalLM. PEFT can attach fresh adapters to compatible named language modules. The Hub supplies no GGUF, original adapter or Ollama digest. Both published shard hashes matched. llama.cpp converter revision 26c4f74c721af944961d61e71f27a9ad41021027 exported BF16 GGUF and the b13400 Windows CPU quantizer produced Q4_K_M. Ollama 0.40.22 imported the GGUF after its direct safetensors quantizer rejected Q4_K_M. The GGUF and served-model hashes are in ai/.runtime/ash-receipt.json. Exact parity between the serving and Transformers templates remains unverified. The card demonstrates a single-question prompt. No quality advantage has been established. [Model card](https://huggingface.co/ash256/qwen3-4b-question-gen) · [Ollama import](https://docs.ollama.com/import) · [PEFT quantization](https://huggingface.co/docs/peft/developer_guides/quantization)

## Frozen comparison

| Arm | System | Retrieval | Terminal sets | Structurally valid | Median pipeline latency | Output tokens per HTTP second |
|---|---|---|---:|---:|---:|---:|
| E01 | Original Qwen3.5 | None | 96 | 90 | 16.98 s | 75.95 |
| E02 | Original Qwen3.5 | BGE-FAISS, top 5 | 96 | 94 | 20.02 s | 76.32 |
| E03 | Ash Qwen3 | None | 0 of 96 | Pending | Pending | Pending |
| E04 | Ash Qwen3 | BGE-FAISS, top 5 | 0 of 96 | Pending | Pending | Pending |

Throughput divides total completion tokens by total recorded HTTP seconds, including retries. It includes prompt processing and transport. Median pipeline latency uses all terminal cases. The frozen baseline has no per-case peak VRAM field. The historical lexical arm contributed 94 passes and two failures in 96 sets. It remains part of the original three-arm study.

`ai/evaluation/ablation/mission004.json` binds the comparison to the frozen manifest. Its 32 scenarios, seeds 17/29/43, shuffled schedule, grammar, rubric, corpus/index hashes and sampler settings are inherited. Temperature is 0.2, top-p 0.95, top-k 20, presence penalty 1.5, context 8,192, output cap 4,096 and maximum two attempts. The original Ollama version was 0.40.17. The paired-case inventory is bound by SHA-256, including baseline result bytes, first-request bytes and MLflow IDs. Candidate runtime version, template hash, conversion receipt and digest are recorded. Each first candidate payload must equal its archived partner with only the served model name changed. An interrupted request stays terminal. New results use a separate MLflow experiment. GPU polling records sampled whole-device memory including other processes. The sample interval and OS scheduling can miss shorter peaks.

From `ai/`, the following entry points use local files. The first command materializes the complete comparison plan without starting inference. A fresh output name is required for each plan export. Candidate conversion requires the matching full snapshot in HF_HOME. Use a development-only seven-question smoke before executing the frozen matrix and record its separate MLflow result. Run the local MLflow server backed by the existing database for live runs.

```powershell
.\.venv311\Scripts\python -m roleready_finetuning.benchmark --out .runtime/mission004-plan-v2.json
.\.venv311\Scripts\python -m roleready_finetuning.provision_candidate roleready-ash-8510992:8k .runtime/ash-receipt.json --gguf .runtime/ash-q4.gguf
.\.venv311\Scripts\python -m roleready_finetuning.candidate --development --receipt .runtime/ash-receipt.json --output outputs/mission004/dev-001
.\.venv311\Scripts\python -m roleready_finetuning.candidate --receipt .runtime/ash-receipt.json --output outputs/mission004/run-001
.\.venv311\Scripts\python -m roleready_finetuning.review outputs/mission004/run-001 data/private/mission004-review
.\.venv311\Scripts\python -m roleready_finetuning.ratings data/private/mission004-review PATH_TO_REVIEWER_1 PATH_TO_REVIEWER_2 --out outputs/mission004/human-results.json
```

Distribute each reviewer folder and rubric separately. Keep the private arm key local. Two independent people score relevance, personalization, correctness, difficulty and diversity. They flag unsupported assumptions with evidence and rate citation grounding after the core review. Use the scenario as the independent unit. Report failures, coverage and the number of complete pairs alongside conditional quality estimates. The primary outcome is job relevance. Intervals are nominal pairwise estimates with 10,000 role-stratified resamples and at least 30 fully paired scenarios. Multiple contrasts are exploratory.

## QLoRA preparation

The training target is the official `Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. The project exporter verifies two independent human sign-offs on each exact input and target, enforces the held-out exclusion registry and groups project families. Only after the 256 reviews are complete, use `roleready_training.data export` with the final target and two review files. Use the immutable output directory `data/fine_tuning/personalized-approved-v1`. Run DVC add on that release and commit its pointer before training. Git ignores the underlying data. The manifest includes split checksums, teacher digest, scenario lineage and review receipts.

The training entry point checks that release against the input scenarios, exclusion list, content fingerprints, grouped partitions, Git pointer and DVC status before importing the training stack. It reads train and validation examples for fitting and keeps test examples out of optimization. The pinned tokenizer masks the prompt, checks the exact generation prefix and rejects overlength targets. The actual tokenizer probe recovered only the authored assistant reply and its turn terminator in the active labels.

`finetuning/mission004.json` selects NF4 double quantization, BF16 compute, language self-attention LoRA, rank 8, alpha 16, dropout 0.05, batch 1, accumulation 8, activation checkpointing, learning rate 0.0001 and one epoch. The module pattern excludes vision and linear-attention layers. MLflow records parameters, model revision, Git commit, DVC pointer, manifest, losses, CUDA allocated/reserved peaks, adapter and tokenizer. The optional CPU export merges the adapter into the pinned full model and logs the artifact to the training run. Resume requires a matching lineage receipt and checkpoint under the same output directory. Each resumed invocation gets its own MLflow run with the checkpoint recorded. Test-set quality remains a separate evaluation.

The following commands describe a future approved run. The current dataset has zero eligible targets. Local cache lookup prevents the trainer from implicitly fetching weights. Configure HF_HOME to the project cache and provision the official full checkpoint before a future GPU-fit test.

```powershell
$env:HF_HOME = (Resolve-Path .runtime/huggingface).Path
.\.runtime\qlora-env\Scripts\python -m roleready_finetuning.train --output .runtime/training/r001
.\.runtime\qlora-env\Scripts\python -m roleready_finetuning.train --output .runtime/training/r001 --resume .runtime/training/r001/checkpoint-12
.\.runtime\qlora-env\Scripts\python -m roleready_finetuning.export_model .runtime/training/r001/adapter .runtime/training/r001-merged
```

The isolated Python 3.11.18 environment contains 82 pinned packages and passed uv pip check. Run `ai/finetuning/setup-qlora.ps1` from the AI directory to reproduce it. CUDA PyTorch 2.11.0+cu128 and bitsandbytes 0.51.0 returned a finite NF4 input gradient on a small tensor. PEFT 0.22.0 attached 1,572,864 trainable parameters to the expected 32 full-attention projections on the metadata-only Qwen3.5 architecture. The AI suite passed 191 tests with three skips. The original frozen verifier accepted the source, schedule and data hashes after implementation.

Actual checkpoint compatibility, a full backward pass, checkpoint recovery and export of a trained original-model adapter remain unmeasured. No training losses, candidate-quality ratings or approved reference answers are available.

## Local development result on 17 December

The Ash Q4_K_M development case passed the seven-question RoleReady contract on its first request. It used one synthetic CV/job pair without retrieval. The request consumed 937 input tokens and generated 1,066 output tokens in 215.962 HTTP seconds (4.94 output tokens per HTTP second). Pipeline latency was 216.003 seconds and sampled whole-device peak memory was 5,181 MiB. This single observation includes serving overhead. Qualitative scores remain pending.

MLflow development run 2979c3abad984b4ca6f1a469dd169038 links Git revision 4fa3782, the DVC lock, conversion metadata and served digest fb67142f3ae9997f8575e32fd9acd0c7259fb78d6d296aef2f34619f3939c400. The comparison inventory is preparation run 714114d09bcc4d87961320f8b1090253. The development case is excluded from all four benchmark arms.

To rebuild the GGUF, check out the converter revision above, install its gguf-py package and sentencepiece, then run convert_hf_to_gguf.py on the pinned snapshot with --outtype bf16 --outfile .runtime/ash-bf16.gguf. Run the b13400 llama-quantize executable with arguments .runtime/ash-bf16.gguf .runtime/ash-q4.gguf Q4_K_M before the provisioning command.
