# Command line (`llama3`)

> Block on the command-line host: what it runs, its options and how they map to the runtime, its
> output, the cost ruler and the recall measurement. Code: `src/Hosts/Llama3.CLI`
> (`Cli/Arguments.fs`, `Cli/Output.fs`, `Bench/ReferenceConversation.fs`,
> `Bench/ConversationBench.fs`, `Bench/RecallBench.fs`, `Program.fs`).

## 1. Behavior

```bash
dotnet build -c Release
L="dotnet src/Hosts/Llama3.CLI/bin/Release/net11.0/llama3.dll"
$L                                         # stories15M, "I have a dream", 50 steps: the llama3.cu output
$L "Explain AI" -m ~/models/Qwen3-0.6B-Q8_0.gguf
$L -m model.gguf --chat                    # interactive chat
$L -m model.gguf --gpu-mem 1500 --plan     # placement plan only
$L --devices
$L bench conversation -m model.gguf --out ~/llama3-data/bench/run   # the cost ruler (section 4)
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
  `llama3.cu` (token count and tokens per second), otherwise the prompt's tokens (with those fed,
  when a chat turn reused cached ones) and the rate of those fed, the generated tokens and their
  rate, and the stop reason. `--profile` adds the per-phase table.

## 2. Options

| Group | Option | Runtime field / effect |
|---|---|---|
| model | `-m, --model <path>` | `.gguf` or llama2.c `.bin` (default `models/stories15M.bin`) |
| | `-z, --tokenizer <path>` | `TokenizerPath` |
| | `--no-mmap`, `--load-concurrency <n>` | `UseMmap = false`, `LoadConcurrency` |
| | `--ctx <n>` | `ContextLength` |
| | `--step-tokens <n>`, `--step-sequences <n>` | `StepTokens`, `StepSequences` |
| execution | `--mode cpu\|gpu\|hybrid` | `ExecutionMode` |
| | `--gpus all\|none\|0,1,...`, `--device <n>` | `Devices` |
| | `--gpu-mem <MB>`, `--gpu-reserve <MB>` | `GpuMemoryLimitMB`, `GpuReserveMB` |
| | `--gpu-layers <n>`, `--offload cpu\|stream` | `GpuLayers`, `Offload` |
| | `--kv-cache gpu\|host` | `KvCache` |
| | `-t, --threads <n>` | `CpuThreads` |
| | `--exact-cpu`, `--exact-gpu`, `--cpu-isa avx512\|avx2\|neon\|portable` | `QuantizedCpuActivations = false`, `QuantizedGpuActivations = false`, `CpuIsa` |
| | `--device-graphs <n>` | `DeviceGraphs` (0: plain launches) |
| | `--no-cpu-fallback` | `UseCpuFallback = false` |
| generation | `-n, --max-tokens <n>`, `--steps <n>` | `MaxNewTokens`, `MaxTotalTokens` |
| | `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--seed` | `SamplingSettings` fields |
| | `-s, --system <text>`, `--think`, `--raw`, `--chat` | system prompt, thinking, no chat template, interactive chat |
| info | `--plan`, `--profile`, `--devices`, `-h, --help` | |
| bench | `bench conversation`, `--out <dir>`, `--turns <n>` (300), `--script-seed <n>` (0) | the cost ruler (section 4) |

Unset generation options keep the model's defaults (`Legacy` for llama2.c, otherwise `Default`
with the model's recommended sampling from `general.sampling.*`).

## 3. Validation and errors

Every value is parsed into its type, and a failure names the option and the offending text.
Contradictory combinations are rejected together, for example `--device` with `--gpus`, `--mode cpu`
with GPUs selected, `--mode gpu` with `--gpus none`, `--raw` with `--chat`, `--plan` with `--chat`
or `--profile`, `--gpu-layers` outside hybrid mode, `--load-concurrency` without `--no-mmap`,
`bench conversation` without `--out`, with a prompt, or with `--raw`, `--chat` or `--plan`; the
bench options are accepted only after `bench conversation`, and `bench` names no other bench.
Argument errors print the usage and exit with code 2. Runtime errors print the exception message
(the base exception of an `AggregateException`) and exit with code 1; `LLAMA3_DEBUG=1` adds the
stack trace.

## 4. The cost ruler (`bench conversation`)

`llama3 bench conversation` runs the reference conversation through a mind's `Conversation` (block
13), which shows the whole dialogue every turn: the baseline a bounded working memory has to
flatten. The script's messages are said by a person through the client `bench`. Replies are greedy
unless a sampling option (`--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--seed`)
is given, and each is bounded by `-n` (512 by default); the run stops when a turn does not fit
`--ctx`. The first Ctrl+C stops the run after the turn in flight, so every recorded reply is whole;
a second one ends the process at once, as a crash would.

The reference conversation (`ReferenceConversation.build turns seed`) is the same for a seed and a
length, whatever the runtime (its generator is `SplitMix64` of `Llama3.Core`, its draws in a range
without modulo bias), and is identified by an XxHash64 of its turns. A fictional user tells facts
about her life between unrelated questions whose answers are long, changes some facts, tells some
with relative dates ("yesterday", "this morning"), moves from Curitiba (`America/Sao_Paulo`) to
Lisbon (`Europe/Lisbon`), and is then asked about everything:

| Kind | Turn |
|---|---|
| `Fact`, `LateFact` | tells a fact; late facts are asked about three to five turns after |
| `Update` | changes a fact told before (the move among them) |
| `Filler` | an unrelated question; in the conversation's order, every subject once per round, each round in another form |
| `Ask` | asks about a fact or its current value |
| `History` | asks for every value a fact has had (all of them must be named) |
| `When` | asks for the date of something told with a relative date, resolved against the date of the message that told it |
| `Repeat` | the same question as an earlier one, twice at the end |

Facts take the first 70% of the first part and updates its last 30%; the second part asks every
question, each followed by an unrelated one, with the late facts anchored anywhere in it at least
seven turns apart. Every question names the turns it asks about. The
clock is fixed: sessions of 3 to 10 messages minutes apart, 1 to 9 days between sessions,
starting at 08:00 to 21:59 local time, kept as an instant so changing zones never moves it back;
the move opens a session in the new zone. Too few turns for the story raise an error naming the
minimum.

An answer is right when every group of the question's expected words has one of its alternatives
as whole words (a trailing `*` marks a stem; a word's edges are letters, numbers or marks by this
build's Unicode data), compared folded (`Unicode.fold`, block 03): without regard to case, accents or
compatibility forms. Words of a value that changed are reported, not scored.

The run's directory holds:

| File | Content |
|---|---|
| `script.tsv` | the conversation: its identity, then every turn with its kind, time, text, expected words, outdated words and the turns it asks about |
| `minds/` | the mind (user `bench`, chat `reference`) and the model fingerprint cache |
| `turns.tsv` | per answered turn, from the mind's events: kind, time, prompt tokens, tokens the conversation's session held before the turn (after its last turn or restore), tokens fed, tokens generated, why generation stopped (`stop` at the end of the turn, `length` at the token limit, `context`, `cancelled`, `halted`), time to the first token and of the turn (they start when the turn begins, so they include recording the message and rendering the dialogue; empty without a first token), the bytes of keys and values the session holds after the turn (float32 caches), the probe's result and whether the answer mentions an outdated value, and `1` on the first turn of a resumed run |
| `transcript.tsv` | per answered turn: the message and the reply (tabs, newlines and backslashes escaped) |

The mind is the truth of a run. Running again in the same directory resumes: a message said but
not answered (a crash or a second Ctrl+C mid-turn) is answered first (`Conversation.Answer`), then
the script goes on. Each report is completed on its own: a report without its header is begun
again, a last line torn by a crash is cut, and the rows and lines it misses are rebuilt from the
mind's episodes and its events (read once, grouped by turn). A directory that holds another
script is refused (exit code 2), as is a mind whose turns are not the script's.

## 5. The recall measurement (`bench recall`)

`llama3 bench recall --out <dir> --embedder <gguf> [--embedder <gguf> ...] [--replies <dir>]`
measures how each embedder finds what a question of the reference conversation (`--turns`,
`--script-seed`, the same script as the cost ruler's) asks about. It loads no `-m` model: each
`--embedder` is an encoder (GGUF architecture `bert`, `EncoderEmbedder`) or an embedding model of
the engine (`Llama3.load` with the command line's model options).

With `--replies`, a cost ruler's output (its `script.tsv` header must be this script's and its
mind's messages the script's), the replies its mind holds join the messages they answer, a minute
after each, with their origin (the model that generated them). The run's mind (`<out>/minds`, user
`bench`, chat `recall`) holds every message of the script at its date, said by a person through the
client `bench`, each of the first replies after its message: what it already holds must begin that
sequence (a run stopped while saying it is completed), and a mind of another script or with other
replies is refused, as are a missing ruler, a ruler of another script and an `--embedder` given
twice (exit code 2). Each embedder embeds every episode in a float16 view of that mind (kept, so a
later run embeds nothing again) and calibrates it (`Calibrate`, block 13).

Every question (a turn with `About`) is then ranked against every episode said before it: the query
is the stored vectors of all the question's passages, and an episode's similarity is the best of
its passages' to any of them. A fact's rank is the count of the other episodes at or above its
similarity (a tie counts against it); a fact without a vector is not found. The metrics: recall at
1, 5 and 10 (the first fact among the first k), the share of questions with all their facts in the
first 10, the mean reciprocal rank of the first fact, the share of the exact top 10 passages that
`Nearest` finds with its default candidates (the top 10 with every passage said before the question
a candidate, against the top 10 from the 40 nearest by signature; `hamming10`), and for the
calibrated thresholds 0.5 to 0.9 the share of facts at or above the threshold and the mean count
per question of other episodes at or above it (`-` when the embedder could not be calibrated).
`recall.tsv` holds one row per embedder (its file name, calibration anchors and metrics), also
printed.