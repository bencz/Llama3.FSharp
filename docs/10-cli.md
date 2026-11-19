# Command line (`llama3`)

> Block on the command-line host: what it runs, its options and how they map to the runtime, and
> its output. Code: `src/Hosts/Llama3.CLI` (`Cli/Arguments.fs`, `Cli/Output.fs`, `Program.fs`).

## 1. Behavior

```bash
dotnet build -c Release
L="dotnet src/Hosts/Llama3.CLI/bin/Release/net11.0/llama3.dll"
$L                                         # stories15M, "I have a dream", 50 steps: the llama3.cu output
$L "Explain AI" -m ~/models/Qwen3-0.6B-Q8_0.gguf
$L -m model.gguf --chat                    # interactive chat
$L -m model.gguf --gpu-mem 1500 --plan     # placement plan only
$L --devices
```

- With `--plan`, the plan is printed and the program exits (the file is only mapped).
- Otherwise the model is loaded; its name, architecture, dimensions, load time, plan and backends
  go to standard error.
- A chat template that cannot be used is reported on standard error, and the model runs raw
  completion only.
- `--chat`, or no prompt on a model with a usable chat template (and no `--raw`), starts an
  interactive chat: the prompt, if given, is the first message; an empty line or `/exit` quits;
  `/reset` clears the conversation; Ctrl+C cancels the current turn (the conversation stays as it
  was before it, see [08](08-generation-sessions-and-sampling.md)).
- Otherwise one prompt is generated (default "I have a dream").
- Generated text goes to standard output as UTF-8; reasoning tokens are rendered dimmed when the
  output is a terminal. Statistics go to standard error: for llama2.c models the same line as
  `llama3.cu` (token count and tokens per second), otherwise prompt and generation tokens and rates
  and the stop reason. `--profile` adds the per-phase table.

## 2. Options

| Group | Option | Runtime field / effect |
|---|---|---|
| model | `-m, --model <path>` | `.gguf` or llama2.c `.bin` (default `models/stories15M.bin`) |
| | `-z, --tokenizer <path>` | `TokenizerPath` |
| | `--no-mmap`, `--load-concurrency <n>` | `UseMmap = false`, `LoadConcurrency` |
| | `--ctx <n>` | `ContextLength` |
| execution | `--mode cpu\|gpu\|hybrid` | `ExecutionMode` |
| | `--gpus all\|none\|0,1,...`, `--device <n>` | `Devices` |
| | `--gpu-mem <MB>`, `--gpu-reserve <MB>` | `GpuMemoryLimitMB`, `GpuReserveMB` |
| | `--gpu-layers <n>`, `--offload cpu\|stream` | `GpuLayers`, `Offload` |
| | `--kv-cache gpu\|host` | `KvCache` |
| | `-t, --threads <n>` | `CpuThreads` |
| | `--exact-cpu`, `--cpu-isa avx512\|avx2\|neon\|portable` | `QuantizedCpuActivations = false`, `CpuIsa` |
| | `--no-cpu-fallback` | `UseCpuFallback = false` |
| generation | `-n, --max-tokens <n>`, `--steps <n>` | `MaxNewTokens`, `MaxTotalTokens` |
| | `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--seed` | `SamplingSettings` fields |
| | `-s, --system <text>`, `--think`, `--raw`, `--chat` | system prompt, thinking, no chat template, interactive chat |
| info | `--plan`, `--profile`, `--devices`, `-h, --help` | |

Unset generation options keep the model's defaults (`Legacy` for llama2.c, otherwise `Default`
with the model's recommended sampling from `general.sampling.*`).

## 3. Validation and errors

Every value is parsed into its type, and a failure names the option and the offending text.
Contradictory combinations are rejected together, for example `--device` with `--gpus`, `--mode cpu`
with GPUs selected, `--mode gpu` with `--gpus none`, `--raw` with `--chat`, `--plan` with `--chat`
or `--profile`, `--gpu-layers` outside hybrid mode, `--load-concurrency` without `--no-mmap`.
Argument errors print the usage and exit with code 2. Runtime errors print the exception message
(the base exception of an `AggregateException`) and exit with code 1; `LLAMA3_DEBUG=1` adds the
stack trace.
