# Benchmark extraction with QLoRA

Use this directory from the repository root. It trains a rank-8 adapter for [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) using PEFT, PyTorch and bitsandbytes. The model sees an assistant completion after a system message and a user prompt. Training masks the prompt so the loss rewards only the assistant turn.

## Data and evaluation

[`task.py`](task.py) generates 86 training examples. Five paraphrases draw on [BERT](https://arxiv.org/abs/1810.04805), [the Transformer](https://arxiv.org/abs/1706.03762) and [ResNet](https://arxiv.org/abs/1512.03385). The other records use fictional benchmark rows and examples with no reportable result. Fourteen multi-row examples mirror the library format. The seven held-out inputs cover new entities, a pair of results and two abstentions.

The evaluation reports schema validity, quote containment and equality with the entire expected result list. A verbatim quote alone cannot prove that a model, dataset and number belong together. The application checks them again and routes questionable claims to the review queue. Keep generated fixtures out of the paper index.

These small holdouts are checks for regressions. Evaluate with a larger, independently labeled set before relying on the results outside the demo.

## Reproduce the run

The [bundled adapter](adapter/) contains the learned rank-8 projections for this task. The original [Qwen base](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) is downloaded separately. Its [license and attribution](adapter/LICENSE) accompany the adapter. This project froze the base and trained the additional projections on the examples described above.

To use these weights, install the training dependencies and skip the training command. The evaluator and development server use a new run in `artifacts/adapter` when present and otherwise use `training/adapter`. Pass `--adapter training/adapter` to select the bundled run explicitly.

Use Python 3.12 and an NVIDIA driver compatible with CUDA 12.8. Create an isolated training environment to keep GPU packages separate from the web app. The first load downloads around 1 GB of model files. A local copy of the same snapshot can be selected with `--base PATH` on each command.

```powershell
python -m venv .venv-train
.\.venv-train\Scripts\Activate.ps1
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r training/requirements.txt
python -m unittest training.test_data
python -m training.train
python -m training.evaluate --compare
```

On Linux use `source .venv-train/bin/activate` for activation. For a short installation check, run `python -m training.train --limit 4 --epochs 1 --output artifacts/smoke`. The default training run writes the adapter and `run.json` to `artifacts/adapter`. Use a fresh `--output` directory for another run and pass that directory as `--adapter` to the evaluator and server. The evaluator saves full predictions under `artifacts/`. Use `--cpu` with evaluation or serving when CUDA is unavailable. CPU inference loads the base in float32, so results can differ from 4-bit inference.

Training uses [NF4 plus double quantization](https://huggingface.co/docs/peft/main/en/developer_guides/quantization), FP16 compute, frozen base weights, and LoRA projections on Q, K, V and attention output. Defaults are two epochs, one example per microbatch, two microbatches per update, gradient clipping at 1.0 and cosine decay from 0.0002. The run record includes a data fingerprint, update count, loss by epoch, elapsed time and peak allocated CUDA memory. `--checkpointing` reduces activation memory at the cost of extra compute.

## Run locally on Windows or Linux

Start the loopback-only development server from the training environment.

```powershell
python -m training.serve
```

In a separate shell for the web app, enable the trained model **before starting the application**.

```powershell
$env:FOLIO_MODEL_URL = "http://127.0.0.1:8001/v1"
```

The development server implements the non-streaming chat requests used here with greedy decoding and one inference at a time. It accepts extra request fields but has no constrained JSON decoder. Pydantic AI validates the output and the app uses its local parser on service or validation errors. Omit the environment variable to keep the model disabled. The default adapter name is `benchmark-extractor`.

With either server running, run `python -m training.probe` from the second shell. It uses a held-out prompt, prints the raw prediction and exits unsuccessfully if the result fails the fixture check.

## Prepare the serving weights for vLLM

Run this once from an environment with the training dependencies. The command downloads the pinned Qwen snapshot if necessary. To use a local snapshot, append `--base PATH`. Use `--cpu` for export on a host without CUDA. Training still uses CUDA.

```powershell
python -m training.export_base
```

The exporter uses the training NF4 settings, then reconstructs the frozen weights as dense FP16 tensors in `artifacts/vllm-base` (about 1 GB). The adapter stays separate. This step matters for the bundled adapter. In a controlled Transformers check the original FP16 base with the adapter returned an empty list for both the PineLite and EfficientNet-B7 prompts. The reconstructed base with the same adapter extracted both correctly. Two regression checks cannot establish a general comparison of precision levels.

The export stays local and is excluded from Git. CPU and CUDA rounding can differ. Run the probes below on the actual serving engine after changing the export or device. Do not quantize this export again. Use the original snapshot for training and NF4 evaluation.

### CPU development server

For a smaller local process after exporting, use `python -m training.serve --cpu-bf16 --base artifacts/vllm-base --adapter training/adapter`. It loads the reconstructed weights in bfloat16 through Transformers. It shares the chat API and probes with vLLM. The full vLLM engine has a separate verification workflow below.

### Serve with vLLM on a Linux GPU

Use a separate [vLLM-compatible GPU environment](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) with the trained adapter directory available. Stop the development server before reusing its port.

```bash
vllm serve "$PWD/artifacts/vllm-base" \
  --host 127.0.0.1 --port 8001 --dtype half --max-model-len 4096 \
  --enable-lora --max-lora-rank 8 --lora-modules "benchmark-extractor=$PWD/training/adapter"
```

[vLLM loads the adapter by name](https://docs.vllm.ai/en/stable/features/lora/) on the half-precision base and manages the attention KV cache with paged blocks. The URL and model name above stay the same. Check `curl http://127.0.0.1:8001/v1/models` for the adapter before starting the web app. The vLLM deployment and the Transformers development server use different inference engines and numerical precision.

### Docker CPU serving

The separate [x86-64 CPU service](../compose.vllm.yaml) mounts the exported base and adapter read-only and publishes port 8001 on loopback. Use Docker with Linux containers. Close any development server using that port. Run from the repository root after the export. Set `FOLIO_BASE_DIR` only if the reconstructed weights are in another directory.

```powershell
docker compose -f compose.vllm.yaml up -d
docker compose -f compose.vllm.yaml logs -f model
```

With the model ready, run these commands in the **application** environment. The first probe checks an unseen fictional benchmark, the second sends an EfficientNet evidence note through Pydantic AI and checks its citation. Both return a nonzero exit code on failure, including a fallback to the parser.

```powershell
$env:FOLIO_MODEL_URL = "http://127.0.0.1:8001/v1"
python -m training.probe
python -m folio.probe
python -m uvicorn folio.app:app --port 8000
```

Stop the model with `docker compose -f compose.vllm.yaml down`. The container disables external model downloads. Ensure that the local base and the adapter match before starting it.

### Manual CI check

On GitHub, open **Actions → Verify the vLLM adapter → Run workflow**. The [workflow](../.github/workflows/vllm.yml) downloads the pinned base, reconstructs it on CPU and serves the committed adapter in the pinned Docker image. It waits for the adapter by name, runs both probes and tears down the service. This check consumes runner time only when started manually. The ordinary test suite runs without a model server.
