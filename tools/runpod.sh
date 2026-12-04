#!/usr/bin/env bash
# Prepares a RunPod pod for Llama3.FSharp: the hardware report, system packages, the .NET SDK, the
# repository built in Release, the models of the chosen sets and, optionally, the test suite.
#
# Pod: any image with the NVIDIA driver mounted, e.g. the "Runpod Ubuntu 24.04" template
# (runpod/base, sshd started from the account's SSH key); no CUDA toolkit is needed. Put the
# network volume on /workspace: the SDK, the NuGet cache, the repository, the build and the models
# live there and survive the pod, so a new pod on the same volume only runs this script again
# (it skips what is done). A HF token, when given, stays in /root, which does not outlive the pod.
#
# usage: bash tools/runpod.sh                 report, SDK, build, the "test" models
#        MODELS="test bench" bash ...         model sets (none: no downloads)
#                                             test:  every model the suite looks up (~62 GB)
#                                             bench: the measured-results table on large GPUs (~76 GB)
#                                             large: Qwen3-235B-A22B Q4_K_M, three splits (~142 GB)
#        EXTRA="repo file ..." bash ...       more files, pairs of repo and path on huggingface.co
#        TESTS=fast|slow bash ...             then the suite (slow adds LLAMA3_SLOW_TESTS); with a
#                                             GPU it runs with LLAMA3_REQUIRE_ALL=1 unless STRICT=0
#        REF=<branch or commit> bash ...      what to build (default main)
#        MODELS_ONLY=1 bash ...               downloads only (no SDK, repository, build or tests): a cheap
#                                             CPU pod on the same volume fills it for the GPU pods
#        non-interactive: HF_TOKEN
#
# Every file of the bench, large and EXTRA sets is checked before it is downloaded: its GGUF header
# is read over HTTP ranges and a file with an architecture or a tensor type this engine does not
# load is skipped. Files that exist only on the reference machine (converted there) are listed at
# the end with the rsync command that copies them.

set -euo pipefail

WORK=${WORK:-/workspace}
REPO_URL=${REPO_URL:-https://github.com/bencz/Llama3.FSharp.git}
REF=${REF:-main}
DOTNET_CHANNEL=${DOTNET_CHANNEL:-11.0}
MODELS=${MODELS:-test}
MODELS_ONLY=${MODELS_ONLY:-0}
EXTRA=${EXTRA:-}
TESTS=${TESTS:-none}

SRC="$WORK/Llama3.FSharp"
MODEL_DIR="$WORK/models"
LOG_DIR="$WORK/logs"
HF_HEADER=/root/.hf-header
trap 'rm -f "$HF_HEADER"' EXIT # the HF token never stays behind

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" -eq 0 ] || die "run as root (the RunPod default)"
case "$TESTS" in none|fast|slow) ;; *) die "TESTS is none, fast or slow" ;; esac
[ "$MODELS_ONLY" = 1 ] && [ "$TESTS" != none ] && die "MODELS_ONLY=1 runs no tests"
mkdir -p "$WORK" "$MODEL_DIR" "$LOG_DIR"

# ---------------------------------------------------------------------------------------------------------------
step "hardware"
GPUS=0
if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,compute_cap,driver_version --format=csv,noheader
    GPUS=$(nvidia-smi -L | wc -l)
    # the links between GPUs (NV#: NVLink, PIX/PXB/PHB/SYS: PCIe paths) decide what a pipeline pays
    [ "$GPUS" -gt 1 ] && nvidia-smi topo -m
else
    warn "no NVIDIA GPU: the CUDA tests skip (or fail with STRICT=1)"
fi
lscpu | grep -E '^(Model name|CPU\(s\)|Thread|Core|Socket|NUMA node)'
echo "ISA: $(grep -m1 -o -w -E 'avx2|avx512f|avx512_vnni|asimddp|sve2?' /proc/cpuinfo | sort -u | paste -sd' ')"
free -g | head -2
df -h "$WORK" | tail -1

# ---------------------------------------------------------------------------------------------------------------
step "system packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
ICU=$(apt-cache search --names-only '^libicu[0-9]+$' | awk '{print $1}' | sort -V | tail -1)
apt-get install -y -qq git curl ca-certificates python3 rsync tmux htop less numactl ${ICU:+"$ICU"} >/dev/null

if [ "$MODELS_ONLY" != 1 ]; then
# ---------------------------------------------------------------------------------------------------------------
step ".NET SDK ($DOTNET_CHANNEL) in $WORK/dotnet"
export DOTNET_ROOT="$WORK/dotnet"
export PATH="$DOTNET_ROOT:$PATH"
export NUGET_PACKAGES="$WORK/.nuget/packages"
export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1
curl -fsSL https://dot.net/v1/dotnet-install.sh -o "$WORK/.dotnet-install.sh"
bash "$WORK/.dotnet-install.sh" --channel "$DOTNET_CHANNEL" --install-dir "$DOTNET_ROOT" --no-path >/dev/null
dotnet --version

# what an SSH session sources to reach the SDK, the models and the CLI
cat > "$WORK/env.sh" <<EOF
export DOTNET_ROOT="$DOTNET_ROOT"
export PATH="$DOTNET_ROOT:\$PATH"
export NUGET_PACKAGES="$NUGET_PACKAGES"
export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1
export LLAMA3_MODELS_DIR="$MODEL_DIR"
L="$SRC/src/Hosts/Llama3.CLI/bin/Release/net11.0/llama3"
EOF

# ---------------------------------------------------------------------------------------------------------------
step "repository ($REF)"
if [ -d "$SRC/.git" ]; then
    git -C "$SRC" fetch --quiet origin
else
    git clone --quiet "$REPO_URL" "$SRC"
fi
if git -C "$SRC" rev-parse --verify --quiet "origin/$REF" >/dev/null; then
    git -C "$SRC" checkout --quiet -B "$REF" "origin/$REF"
else
    git -C "$SRC" checkout --quiet --detach "$REF"
fi
git -C "$SRC" log --oneline -1

# ---------------------------------------------------------------------------------------------------------------
step "build (Release)"
dotnet build "$SRC/Llama3.FSharp.slnx" -c Release -nologo > "$LOG_DIR/build.log" 2>&1 \
    || { tail -40 "$LOG_DIR/build.log"; die "build failed, see $LOG_DIR/build.log"; }
grep -E '^ *[0-9]+ (Warning|Error)' "$LOG_DIR/build.log" | tail -2 || true
fi

# ---------------------------------------------------------------------------------------------------------------
# repo and path on huggingface.co, and optionally the path under $MODEL_DIR (by default the same; a split model is
# loaded from its first file). The test set holds what the suite looks up, including models it reads only for their
# tokenizer or template, and the Qwen3-0.6B quantizations that hold the group formats.
TEST_MODELS=(
    "Qwen/Qwen3-0.6B-GGUF Qwen3-0.6B-Q8_0.gguf"
    "unsloth/Qwen3-4B-Instruct-2507-GGUF Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
    "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
    "bartowski/Llama-3.2-1B-Instruct-GGUF Llama-3.2-1B-Instruct-Q4_K_M.gguf"
    "bartowski/Llama-3.2-3B-Instruct-GGUF Llama-3.2-3B-Instruct-Q4_K_M.gguf"
    "Qwen/Qwen2.5-3B-Instruct-GGUF qwen2.5-3b-instruct-q4_k_m.gguf"
    "bartowski/google_gemma-3-4b-it-GGUF google_gemma-3-4b-it-Q4_K_M.gguf"
    "ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-Q8_0.gguf"
    "Qwen/Qwen3-Embedding-0.6B-GGUF Qwen3-Embedding-0.6B-Q8_0.gguf"
    "gpustack/bge-m3-GGUF bge-m3-Q8_0.gguf"
    "nomic-ai/nomic-embed-text-v1.5-GGUF nomic-embed-text-v1.5.Q8_0.gguf"
    "unsloth/Qwen3-0.6B-GGUF Qwen3-0.6B-Q2_K.gguf matrix/Qwen3-0.6B-Q2_K.gguf"
    "unsloth/Qwen3-0.6B-GGUF Qwen3-0.6B-Q3_K_M.gguf matrix/Qwen3-0.6B-Q3_K_M.gguf"
    "unsloth/Qwen3-0.6B-GGUF Qwen3-0.6B-Q5_K_M.gguf matrix/Qwen3-0.6B-Q5_K_M.gguf"
    "unsloth/Qwen3-0.6B-GGUF Qwen3-0.6B-IQ4_NL.gguf matrix/Qwen3-0.6B-IQ4_NL.gguf"
    "unsloth/Qwen3-0.6B-GGUF Qwen3-0.6B-IQ4_XS.gguf matrix/Qwen3-0.6B-IQ4_XS.gguf"
    "unsloth/Qwen3-0.6B-GGUF Qwen3-0.6B-UD-IQ1_S.gguf matrix/Qwen3-0.6B-UD-IQ1_S.gguf"
)
# converted or quantized on the reference machine, not published: copied with rsync
LOCAL_ONLY=("matrix/Qwen3-0.6B-F32.gguf" "matrix2/Qwen3-0.6B-IQ2_XS.gguf" "matrix2/Qwen3-0.6B-IQ2_M.gguf"
            "matrix2/Qwen3-0.6B-IQ3_XXS.gguf")
# dense Llama and Qwen3 from 8B to 70B, each resident on one 48 GB GPU (the MoE is the test set's 30B-A3B)
BENCH_MODELS=(
    "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
    "Qwen/Qwen3-8B-GGUF Qwen3-8B-Q8_0.gguf"
    "Qwen/Qwen3-32B-GGUF Qwen3-32B-Q4_K_M.gguf"
    "bartowski/Llama-3.3-70B-Instruct-GGUF Llama-3.3-70B-Instruct-Q4_K_M.gguf"
)
LARGE_MODELS=(
    "unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF Q4_K_M/Qwen3-235B-A22B-Instruct-2507-Q4_K_M-00001-of-00003.gguf"
    "unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF Q4_K_M/Qwen3-235B-A22B-Instruct-2507-Q4_K_M-00002-of-00003.gguf"
    "unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF Q4_K_M/Qwen3-235B-A22B-Instruct-2507-Q4_K_M-00003-of-00003.gguf"
)

# Exits 1 and says why when the GGUF at $1 has an architecture or a tensor type this engine does not load (the
# sets GgufConfig.architectureOf and GgmlTypes.isDecodable accept). Reads only the header, over HTTP ranges.
loadable() {
    python3 -I - "$1" "$([ -s "$HF_HEADER" ] && echo "$HF_HEADER")" <<'PY'
import struct, sys, urllib.request
ARCHS = {"llama", "qwen2", "qwen3", "qwen3moe", "inkling2", "inkling2_loop", "bert"}
# F32 F16 Q4_0 Q8_0 Q2_K Q3_K Q4_K Q5_K Q6_K, the IQ formats (16 to 23, 29) and BF16
TYPES = {0, 1, 2, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30}
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
url, auth = sys.argv[1], (open(sys.argv[2]).read().strip() if sys.argv[2] else "")
buf, at = b"", 0
def take(n):
    global buf, at
    while at + n > len(buf):
        req = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (len(buf), 2 * len(buf) + (8 << 20) - 1)})
        if auth:
            k, v = auth.split(": ", 1)
            req.add_header(k, v)
        answer = urllib.request.urlopen(req, timeout=60)
        if answer.status != 206: sys.exit("the server does not answer range requests")
        more = answer.read()
        if not more: sys.exit("the file ends inside its header")
        buf += more
    at += n
    return buf[at - n:at]
u32 = lambda: struct.unpack("<I", take(4))[0]
u64 = lambda: struct.unpack("<Q", take(8))[0]
text = lambda: take(u64()).decode("utf-8", "replace")
def value(t):
    if t == 8: return text()
    if t == 9:
        et, n = u32(), u64()
        if et in SIZES: take(SIZES[et] * n)
        else:
            for _ in range(n): value(et)
        return None
    take(SIZES[t])
if take(4) != b"GGUF": sys.exit("not a GGUF file")
u32()
tensors, kvs = u64(), u64()
arch, bad = None, {}
for _ in range(kvs):
    key, t = text(), u32()
    v = value(t)
    if key == "general.architecture": arch = v
for _ in range(tensors):
    name = text()
    take(8 * u32())
    t = u32()
    u64()
    if t not in TYPES: bad.setdefault(t, name)
problems = (["architecture " + arch] if arch is not None and arch not in ARCHS else []) \
    + ["ggml type %d (first in %s)" % (t, n) for t, n in sorted(bad.items())]
if problems: sys.exit("; ".join(problems))
PY
}

# $1 "check" to read the header first (else "trust"), $2 repo, $3 path, $4 the path under $MODEL_DIR (default $3).
# The .part file holds the etag of what is being fetched: a file changed upstream since is fetched again whole.
fetch() {
    local mode=$1 repo=$2 file=$3 out="$MODEL_DIR/${4:-$3}" url="https://huggingface.co/$2/resolve/main/$3"
    if [ -s "$out" ] && ! [ -e "$out.part" ]; then
        echo "have $file"
        return
    fi
    local auth=()
    [ -s "$HF_HEADER" ] && auth=(-H "@$HF_HEADER")
    if [ "$mode" = check ]; then
        local why
        if ! why=$(loadable "$url" 2>&1); then
            warn "skipped $repo/$file: $why"
            return
        fi
    fi
    echo "downloading $file"
    mkdir -p "$(dirname "$out")"
    local head etag size
    head=$(curl -sIL --retry 3 "${auth[@]}" "$url" | tr -d '\r') || head=
    etag=$(awk -F': ' 'tolower($1) == "etag" {e = $2} END {print e}' <<< "$head")
    size=$(awk -F': ' 'tolower($1) == "content-length" {n = $2} END {print n}' <<< "$head")
    if [ -n "$size" ] && [ -e "$out.part" ] && [ "$(cat "$out.part")" = "$etag" ] && [ "$(stat -c %s "$out" 2>/dev/null)" = "$size" ]; then
        rm -f "$out.part" # fetched whole before the last run could mark it done
        echo "have $file"
        return
    fi
    if [ -z "$etag" ] && [ -e "$out.part" ]; then
        etag=$(cat "$out.part") # no answer: resume what was being fetched, do not throw it away
    fi
    if [ -e "$out.part" ] && [ "$(cat "$out.part")" != "$etag" ]; then
        rm -f "$out"
    fi
    printf '%s' "$etag" > "$out.part"
    if curl -fL --retry 5 -C - -sS "${auth[@]}" -o "$out" "$url"; then
        rm -f "$out.part"
    else
        warn "failed: $repo/$file (run the script again to resume)"
    fi
}

if [ "$MODELS" != none ] || [ -n "$EXTRA" ]; then
    step "models in $MODEL_DIR ($MODELS${EXTRA:+, extra})"
    if [ -n "${HF_TOKEN:-}" ]; then
        # the token goes in a private file, not on a command line (ps would show it)
        ( umask 077; printf 'Authorization: Bearer %s\n' "$HF_TOKEN" > "$HF_HEADER" )
    fi
    for set in $MODELS; do
        case "$set" in
            none)  ;;
            test)  for m in "${TEST_MODELS[@]}";  do fetch trust $m; done ;;
            bench) for m in "${BENCH_MODELS[@]}"; do fetch check $m; done ;;
            large) for m in "${LARGE_MODELS[@]}"; do fetch check $m; done ;;
            *)     warn "unknown model set: $set (test, bench, large, none)" ;;
        esac
    done
    read -ra pairs <<< "$EXTRA"
    [ $(( ${#pairs[@]} % 2 )) -eq 0 ] || die "EXTRA holds pairs of repo and path"
    for ((i = 0; i < ${#pairs[@]}; i += 2)); do fetch check "${pairs[i]}" "${pairs[i + 1]}"; done
    rm -f "$HF_HEADER"
    df -h "$MODEL_DIR" | tail -1
fi

missing=()
for f in "${LOCAL_ONLY[@]}"; do [ -s "$MODEL_DIR/$f" ] || missing+=("$f"); done

# ---------------------------------------------------------------------------------------------------------------
if [ "$TESTS" != none ]; then
    step "test suite ($TESTS)"
    LOG="$LOG_DIR/tests-$TESTS-$(date -u +%Y%m%dT%H%M%SZ).log"
    vars=(LLAMA3_MODELS_DIR="$MODEL_DIR")
    serial=()
    [ "$TESTS" = slow ] && vars+=(LLAMA3_SLOW_TESTS=1) && serial=(--max-parallel-test-modules 1)
    [ "${STRICT:-$([ "$GPUS" -gt 0 ] && echo 1 || echo 0)}" = 1 ] && vars+=(LLAMA3_REQUIRE_ALL=1)
    [ ${#missing[@]} -eq 0 ] || warn "missing ${missing[*]}: the tests that read them skip or fail"
    echo "${vars[*]}"
    # from the repository: its global.json selects Microsoft.Testing.Platform (--solution is its switch)
    if (cd "$SRC" && env "${vars[@]}" dotnet test --solution Llama3.FSharp.slnx -c Release --no-build "${serial[@]}") > "$LOG" 2>&1; then
        echo "passed"
    else
        warn "the suite failed"
    fi
    grep -E 'total:|failed:|succeeded:|skipped:' "$LOG" | tail -4 || true
    echo "log: $LOG"
fi

# ---------------------------------------------------------------------------------------------------------------
step "done"
cat <<EOF
repo:    $SRC ($REF)$([ "$MODELS_ONLY" = 1 ] && echo ", not set up (MODELS_ONLY=1)" || echo ", built in Release")
models:  $MODEL_DIR
logs:    $LOG_DIR
env:     $([ "$MODELS_ONLY" = 1 ] && echo "none (MODELS_ONLY=1)" || echo "source $WORK/env.sh   (SDK on PATH, LLAMA3_MODELS_DIR, \$L is the CLI)")
EOF
if [ ${#missing[@]} -gt 0 ]; then
    echo
    echo "Only on the reference machine; copy them from there, e.g."
    for f in "${missing[@]}"; do
        echo "  rsync -av --mkpath -e 'ssh -p <port>' ~/models/$f root@<ip>:$MODEL_DIR/$f"
    done
fi
echo
echo "Long runs survive a dropped SSH session inside tmux: tmux new -s llama3"
