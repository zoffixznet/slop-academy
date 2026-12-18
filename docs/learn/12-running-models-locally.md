# Running a model on your own GPU: weights, quantization and memory

About 30 minutes to read, longer if you run the snippets. This guide builds on
[What a language model actually does with your text](01-how-language-models-work.md), which
showed that a model is a file of billions of numbers, and on
[Tokens, the context window and what a chat really is](02-tokens-context-and-chat.md), which
showed that reading a prompt is fast and writing an answer is slow. Here you open the file, load
it onto a graphics card and see where the memory goes. Snippets marked "offline" need only
Python; the others talk to Ollama with the course's models installed.

## Why this matters

The course's chat model, Qwen3 4B, is a 2.5 GB file. Here is how much of the graphics card's
memory it took when loaded three times, with nothing changed but one setting:

```text
file on disk                          2.5 GB
loaded with a 2,048-token window      2.9 GB
loaded with an 8,192-token window     3.9 GB
loaded with a 12,288-token window     4.5 GB
```

Same file, same weights, 1.6 GB apart. The model was trained to handle 262,144 tokens; loaded
with a window that long, it would want over 40 GB, more than most graphics cards have.

Running models on your own hardware means living inside a memory budget, and the budget is
easy to break without any error message: the model still answers, just ten times slower, or
another program on the same card runs out of memory. This guide explains what is in a model
file, what names such as `Q4_K_M` mean and what they cost, where the memory goes once a model is
loaded, and why a model that almost fits is nearly as slow as one that does not fit at all.
Afterwards you can estimate on paper what a model needs before you download it, and check the
estimate against what the card reports.

## What is in a model file

A model's **weights** (also called **parameters**) are the numbers training produced. Qwen3 4B
has 4,022,468,096 of them. They are not one long list. They are stored as named tables of
numbers called **tensors**, and you can list them. This snippet asks Ollama, the program that
runs models locally, to describe the course's chat model, then prints the tables of its first
layer:

```python
import json
import math
import urllib.request

request = urllib.request.Request(
    "http://localhost:11434/api/show",
    data=json.dumps({"model": "slop-qwen3-4b-instruct", "verbose": True}).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request) as response:
    tensors = json.load(response)["tensors"]

total = sum(math.prod(t["shape"]) for t in tensors)
print(f"{len(tensors)} tensors, {total:,} numbers. The first layer's:")
for t in tensors:
    if t["name"].startswith(("token_embd", "blk.0.")):
        shape = " x ".join(f"{n:,}" for n in reversed(t["shape"]))
        print(f"  {t['name']:26} {t['type']:5} {shape}")
```

```text
398 tensors, 4,022,468,096 numbers. The first layer's:
  blk.0.attn_k.weight        Q4_K  1,024 x 2,560
  blk.0.attn_k_norm.weight   F32   128
  blk.0.attn_norm.weight     F32   2,560
  blk.0.attn_output.weight   Q4_K  2,560 x 4,096
  blk.0.attn_q.weight        Q4_K  4,096 x 2,560
  blk.0.attn_q_norm.weight   F32   128
  blk.0.attn_v.weight        Q6_K  1,024 x 2,560
  blk.0.ffn_down.weight      Q6_K  2,560 x 9,728
  blk.0.ffn_gate.weight      Q4_K  9,728 x 2,560
  blk.0.ffn_norm.weight      F32   2,560
  blk.0.ffn_up.weight        Q4_K  9,728 x 2,560
  token_embd.weight          Q6_K  151,936 x 2,560
```

Reading it:

- `token_embd` is the **embedding table**: one row of 2,560 numbers for each of the 151,936
  tokens in the model's vocabulary. A token enters the model as its row.
- `blk.0` is the first **layer**: a fixed set of tables that every token's numbers pass through
  in turn. The `attn_` tables belong to a step called attention and the `ffn_` tables to a step
  called feed-forward, both explained below. The same eleven tables repeat for `blk.1` to
  `blk.35`: this model has 36 layers.
- The middle column says how each table is stored. That is the subject of the next section.

The size of a model follows from one rule: **number of weights times bits per weight, divided by
8, is bytes.** The model's makers publish it at 16 bits per weight, which is 4.02 billion × 16 ÷ 8
= 8.0 GB. The course's copy is 2.5 GB, so it stores about 5 bits per weight.

The file format is **GGUF**. It comes from llama.cpp, the open-source engine that Ollama is built
on, and llama.cpp, Ollama and LM Studio all read it. One GGUF file holds every tensor plus the facts
needed to run it: the architecture, the number of layers, the tokenizer's vocabulary and the chat
template. That is why Ollama can run a model from one download. On Hugging Face, the site where most
open models are published, you will also meet **safetensors** files, which hold the tensors only,
usually at 16 bits; servers built on PyTorch, such as vLLM, load those.

## Quantization: storing each weight in fewer bits

**Quantization** means storing each weight with fewer bits by rounding it to one of a small set
of levels. Start with eight weights, the kind of small numbers a trained layer is full of, and
store them in 4 bits each (offline):

```python
block = [0.021, -0.013, 0.004, -0.030, 0.017, 0.002, -0.008, 0.026]

scale = max(abs(w) for w in block) / 7        # 4 bits: whole numbers from -7 to 7
stored = [round(w / scale) for w in block]    # what goes in the file
restored = [q * scale for q in stored]        # what the model computes with

print("scale   ", round(scale, 5))
print("stored  ", stored)
print("restored", [round(r, 4) for r in restored])
```

```text
scale    0.00429
stored   [5, -3, 1, -7, 4, 0, -2, 6]
restored [0.0214, -0.0129, 0.0043, -0.03, 0.0171, 0.0, -0.0086, 0.0257]
```

The largest weight, -0.030, sets a ruler with 15 marks (-7 to 7), and every weight is recorded
as its nearest mark. The file keeps the small whole numbers plus one scale for the block; the
model multiplies them back out when it runs. Each restored number is close to the original but
not equal: 0.002 became 0.

Real formats do this in **blocks** of 32 or so weights, each with its own scale, so that one
large weight only coarsens the ruler for its own block. The scale costs bits too: 32 weights at
4 bits plus one 16-bit scale is 144 bits, or **4.5 bits per weight**. That is why a "4-bit"
file is never a quarter of the 16-bit size.

How much does the rounding cost at each bit width? This simplified version runs the same scheme
on a table of a million random numbers shaped like real weights (offline; needs numpy, so run
it with `uv run python` from the checkout):

```python
import numpy as np

rng = np.random.default_rng(0)
weights = rng.normal(0, 0.02, size=(1024, 1024))  # small numbers around zero, like real weights


def quantize(w, bits, block=32):
    """Round each block of 32 weights to whole numbers times one shared scale."""
    levels = 2 ** (bits - 1) - 1  # 8 bits: -127..127, 4 bits: -7..7
    blocks = w.reshape(-1, block)
    scale = np.abs(blocks).max(axis=1, keepdims=True) / levels
    return (np.round(blocks / scale) * scale).reshape(w.shape)


for bits in (8, 6, 4, 3, 2):
    error = np.abs(quantize(weights, bits) - weights).mean() / np.abs(weights).mean()
    print(f"{bits} bits ({bits + 16 / 32} per weight): off by {error:5.1%} on average")
```

```text
8 bits (8.5 per weight): off by  0.6% on average
6 bits (6.5 per weight): off by  2.3% on average
4 bits (4.5 per weight): off by 10.2% on average
3 bits (3.5 per weight): off by 23.8% on average
2 bits (2.5 per weight): off by 69.0% on average
```

The general rule: **every bit you remove halves the number of marks on the ruler, so the
rounding error roughly doubles**. At 8 bits it is tiny, at 4 it is noticeable, and below 4 it
runs away. Real formats are cleverer than this toy (they store an offset as well as a scale, pick
scales to minimise the error, and keep the most sensitive tables at more bits), so the toy shows
the shape of the cost, not its size. The size you measure on the model itself, below.

### Reading a quantization name

These are the names you will see on GGUF files and Ollama tags. The bits per weight are averages
over a whole file, worked out from the file sizes llama.cpp lists for one 8-billion-parameter
model; they vary a little from model to model.

| Name | What it means | Bits per weight |
|---|---|---|
| `F16`, `BF16` | not quantized: two kinds of 16-bit number, the format models are published in | 16 |
| `Q8_0` | 8 bits, blocks of 32 with one scale each, the original simple scheme (`_0`) | 8.5 |
| `Q6_K` | 6 bits, "K" scheme (below) | 6.6 |
| `Q5_K_M` | 5 bits, K scheme, medium mix | 5.7 |
| `Q4_K_M` | 4 bits, K scheme, medium mix: most tables at 4 bits, some at 6 | 4.9 |
| `Q4_K_S` | 4 bits, K scheme, small mix: nearly every table at 4 bits | 4.7 |
| `Q3_K_M`, `Q2_K` | 3 and 2 bits | 4.0, 3.2 |
| `IQ4_XS`, `IQ2_M`, ... | "i-quants": newer schemes guided by a record of which weights matter most | 2 to 4.7 |

- **Q** and the number: quantized, and roughly how many bits each weight gets.
- **K**: the "k-quant" schemes added to llama.cpp in 2023. Blocks are grouped into super-blocks
  of 256 weights, and the blocks' own scales are stored in a few bits each. For the same size,
  they lose less than the older `_0` and `_1` schemes (`_1` adds an offset per block).
- **S, M, L**: small, medium, large. How many of the most sensitive tables are kept at a
  higher bit width. `Q4_K_M` stores half of the `attn_v` and `ffn_down` tables in `Q6_K`, the
  rest in `Q4_K`. In the course's model, the embedding table is at 6 bits too.

You can check that on the course's model. Add these lines to the snippet from the previous
section:

```python
from collections import Counter

numbers = Counter()
for t in tensors:
    numbers[t["type"]] += math.prod(t["shape"])
for kind, count in numbers.most_common():
    print(f"{kind:5} {count / total:6.1%} of the numbers")
```

```text
Q4_K   78.0% of the numbers
Q6_K   22.0% of the numbers
F32     0.0% of the numbers
```

`Q4_K` costs 4.5 bits per weight and `Q6_K` 6.56; the `F32` tables are the 145 tiny `_norm`
lists, kept at full 32-bit precision because they are too small to matter. On average, 0.78 ×
4.5 + 0.22 × 6.56 = 4.95 bits, and 4.02 billion × 4.95 ÷ 8 = 2.49 GB: the size of the file.

### What it costs

Ollama publishes a smaller model from the same family, Qwen3 1.7B, at 16, 8 and 4 bits. Here
are all three builds on the same graphics card, at temperature 0 (the most likely token every time):

| Build | File | Next token same as 16-bit | Ten questions right | Writing speed |
|---|---|---|---|---|
| `F16` | 4.1 GB | 400 of 400 (100%) | 8 | 145 tokens/s |
| `Q8_0` | 2.2 GB | 391 of 400 (97.8%) | 9 | 247 tokens/s |
| `Q4_K_M` | 1.4 GB | 355 of 400 (88.8%) | 9 | 325 tokens/s |

The "next token" column comes from eight short texts that the 16-bit build continued for 50
tokens each. At each of those 400 points, every build was given the same text so far and asked
for its single most likely next token. The 8-bit build agreed 391 times; the 4-bit build, 355
times, about eight times in nine. The same small shift shows in single probabilities: after
"The capital of France is", the three builds gave " Paris" 52.6%, 52.5% and 50.6%.

The ten questions tell a different and important story. The 16-bit build answered that the capital
of Burkina Faso is Conakry (it is Ouagadougou); the 8-bit and 4-bit builds got it right. All three
got "Who was the second person to walk on the Moon?" wrong. The most precise build did worst,
because a borderline answer can tip either way when the numbers shift slightly. **Ten questions
cannot see a quality difference of a few percent.** To compare two builds on your own task you need
a few hundred questions and a paired comparison, which
[Is the difference real?](09-statistics-for-evals.md) explains.

Larger measurements agree. The llama.cpp project
[measured every format on Llama 3 8B](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md)
using **perplexity**, a score for how surprised a model is by real text (lower is better), and
the same next-token agreement:

| Build | Perplexity, compared with 16-bit | Next token same as 16-bit |
|---|---|---|
| `Q8_0` | +0.04% | 97.7% |
| `Q6_K` | +0.35% | 96.0% |
| `Q4_K_M` | +2.8% | 91.9% |
| `Q2_K` | +56% | 71.1% |

Studies that score quantized models on real benchmarks agree that 8-bit is close to lossless
and 4-bit keeps most of the quality ([Jin et al., 2024](https://arxiv.org/abs/2402.16775);
[Kurtic et al., 2024](https://arxiv.org/abs/2411.02355)); the table shows how fast quality falls
below 4 bits. The cost differs from model to model: in the same llama.cpp measurements, Llama 2
7B at `Q4_K_M` kept its top token 94.7% of the time against Llama 3 8B's 91.9%, and the small
Qwen3 1.7B above kept it 88.8% of the time.

### Why 4-bit is the usual local choice

- **It fits.** About 5 bits instead of 16 is a third of the memory.
- **It is faster.** Writing each token means reading every weight once (the GPU section below
  explains why), so fewer bytes means more tokens per second: 145 against 325 in the table.
- **It is the best use of a fixed budget.** Tim Dettmers and Luke Zettlemoyer
  [ran 35,000](https://arxiv.org/abs/2212.09720)
  experiments on models from 19 million to 176 billion parameters and found that, for a fixed
  amount of memory, a larger model at 4 bits almost always beat a smaller one at 8 or 16 bits.
  At 3 bits the trend reversed.

So `Q4_K_M` is the build Ollama downloads by default for the course's chat model, and the usual
starting point. Choose 5, 6 or 8 bits when memory allows and a measurement on your task shows
the difference; go below 4 only when the alternative is not running the model at all.

## Just enough of the transformer to explain memory

The file accounts for the weights. The rest of the memory comes from how the model reads text,
so here is the minimum of how a **transformer**, the design behind every model in this course,
handles a token.

Take the sentence "The cat sat on the mat because it was tired." What "it" means is in an
earlier token. To predict well after "it", the model has to pull in information from "cat".

Every token goes through the same stack of layers, 36 in Qwen3 4B. It enters as its row from the
embedding table, 2,560 numbers, and each layer updates those numbers in two steps:

1. **Attention** gathers information from earlier tokens. In every layer, every token produces
   three short lists of numbers: a **query** (what this token is looking for), a **key** (what
   it offers, used for matching) and a **value** (what it passes on). The current token compares
   its query with the key of every earlier token, turns the match scores into shares that add up to
   1, and adds up the earlier tokens' values in those proportions. "it" can match "cat" strongly
   and take mostly from it.
2. **Feed-forward** then works on each token's numbers alone, without looking at other tokens.
   It holds most of the weights: in Qwen3 4B, three quarters of each layer.

After the last layer, the numbers for the last token become the probability of every possible
next token, as in the first guide.

An analogy for attention: a search engine. The query is what you type, the keys are what the
engine matches against, and the values are the pages it returns. It breaks down in two places.
Attention does not return the best match; it blends all earlier tokens, weighted by how well
they match. And queries and keys are not words but numbers learned in training, recomputed in
every layer.

Each layer runs attention several times side by side, as **heads**, each free to look for a
different kind of relation (what "it" refers to, which word a verb belongs to, and so on). Qwen3
4B has 32 query heads per layer. To save memory, they share 8 sets of keys and values, four
query heads to each set. This is called **grouped-query attention**, and the 8 will matter in a
moment.

```mermaid
flowchart TB
    T["New token, as its row<br>from the embedding table"] --> A1
    subgraph L1 ["Layer 1 of 36"]
        A1["Attention: its query against<br>the keys of earlier tokens,<br>a blend of their values"] --> F1["Feed-forward:<br>this token alone"]
    end
    C1[("Cache, layer 1:<br>keys and values of<br>every earlier token")] --> A1
    A1 -- "adds this token's<br>key and value" --> C1
    F1 --> D["Layers 2 to 35,<br>each with its own cache"]
    D --> A36
    subgraph L36 ["Layer 36"]
        A36["Attention"] --> F36["Feed-forward"]
    end
    C36[("Cache, layer 36")] --> A36
    F36 --> P["Probability of every<br>possible next token"]
```

### The KV cache: work the model does not redo

Suppose the prompt is 500 tokens and the model is writing token 501. In every layer, token 501
needs the keys and values of tokens 1 to 500. Those have not changed since they were computed:
tokens only ever look back, never forward, so token 7's key in layer 12 is the same however much
text follows it. So the server keeps them. The kept keys and values are the **KV cache**. For
each new token, the model computes only that token's query, key and value in each layer, adds
the key and value to the cache and reads the rest.

Without the cache, writing each new token would mean running the whole text so far through all
36 layers again, and every token would take longer than the one before. With it, reading the
prompt (the **prefill** from the second guide) fills the cache, and each written token (a
**decode** step) adds one entry per layer.

The price is memory. For each token, each layer stores a key and a value for each of the 8
key-value heads, 128 numbers each, at 16 bits (2 bytes) per number:

```text
2 (key and value) × 36 layers × 8 heads × 128 numbers × 2 bytes = 147,456 bytes per token
147,456 bytes × 8,192 tokens = 1.21 GB
```

The general rule: **cache bytes = 2 × layers × key-value heads × head size × bytes per number ×
tokens.** All four model numbers are in the model's metadata; `ollama show --verbose` lists
them as `block_count`, `head_count_kv` and `key_length` (the head size). Without grouped-query
attention, all 32 heads would keep their own keys and values and the cache would be four times
as large: 4.8 GB at 8,192 tokens. That is why two models with weights of the same size can need
very different amounts of memory at the same window.

### The cache is reserved for the window you configure

Here is the course's chat model loaded at four window sizes. Each time the prompt was two words,
"Say OK.", and the memory was read from Ollama afterwards:

| Context window | Memory on the card | Change | Formula's cache for the extra tokens |
|---|---|---|---|
| 2,048 | 2.87 GB | | |
| 4,096 | 3.18 GB | +0.30 GB | 0.30 GB |
| 8,192 | 3.87 GB | +0.70 GB | 0.60 GB |
| 12,288 | 4.49 GB | +0.61 GB | 0.60 GB |

A two-word prompt, yet each larger window cost what the formula says: Ollama reserves the cache
for the whole window when it loads the model. (The working space grows slightly with the window
too, which is the extra 0.1 GB in one row.) Two consequences:

- **The window is a memory decision.** Qwen3 4B was trained for 262,144 tokens. At that window
  the cache alone would be 38.7 GB. You choose the largest window the task needs, not the
  largest the model allows. If a server handles several requests at once, each gets its own
  cache: [Ollama's FAQ](https://docs.ollama.com/faq) says parallel requests multiply the context
  by their number.
- **A fuller window is also slower.** Every new token reads every stored key and value. Writing
  the same answer, the model managed 139 tokens per second after a 22-token prompt and 116 after
  a 4,310-token prompt.

Ollama can also store the cache itself at 8 bits (the `OLLAMA_KV_CACHE_TYPE` setting, `q8_0`),
which its documentation says uses about half the memory "with a very small loss in precision".
It applies to every model the server runs, and only where the faster attention code Ollama
calls Flash Attention is in use.

## Where the memory goes: a worked sum

Put together, for Qwen3 4B in its 4-bit build with an 8,192-token window:

```text
weights     4.02 billion × 4.95 bits ÷ 8          2.49 GB   fixed
KV cache    147,456 bytes × 8,192 tokens          1.21 GB   grows with the window
the rest    working space for one pass, and the   0.17 GB   roughly fixed
            runtime's own bookkeeping
total, as Ollama reports it                       3.87 GB
```

You can make the estimate before downloading anything (offline):

```python
def estimate_gb(params, bits_per_weight, layers, kv_heads, head_dim, context, cache_bytes=2):
    """Weights and KV cache in GB. Add a few hundred MB of working space on top."""
    weights = params * bits_per_weight / 8
    cache = 2 * layers * kv_heads * head_dim * cache_bytes * context  # 2: a key and a value
    return weights / 1e9, cache / 1e9


qwen3_4b = {"params": 4.02e9, "layers": 36, "kv_heads": 8, "head_dim": 128}
for bits, context in [(4.95, 2048), (4.95, 8192), (4.95, 32768), (4.95, 262144), (8.5, 8192), (16, 8192)]:
    weights, cache = estimate_gb(bits_per_weight=bits, context=context, **qwen3_4b)
    print(f"{bits:5} bits, {context:>7,} tokens: weights {weights:4.2f} GB + cache {cache:5.2f} GB")
```

```text
 4.95 bits,   2,048 tokens: weights 2.49 GB + cache  0.30 GB
 4.95 bits,   8,192 tokens: weights 2.49 GB + cache  1.21 GB
 4.95 bits,  32,768 tokens: weights 2.49 GB + cache  4.83 GB
 4.95 bits, 262,144 tokens: weights 2.49 GB + cache 38.65 GB
  8.5 bits,   8,192 tokens: weights 4.27 GB + cache  1.21 GB
   16 bits,   8,192 tokens: weights 8.04 GB + cache  1.21 GB
```

Read it as a menu. At 32,768 tokens the cache is twice the size of the weights. The 8-bit build
with an 8,192-token window needs about as much as the 4-bit build at 20,000 tokens. Then
measure, because the estimate is only as good as its inputs. This snippet loads the model at two
windows and reads what Ollama reports (`size_vram` is the part on the graphics card, `size` the
whole model):

```python
import json
import urllib.request

MODEL = "slop-qwen3-4b-instruct"


def ollama(endpoint, body=None):
    request = urllib.request.Request(
        f"http://localhost:11434/api/{endpoint}",
        data=json.dumps(body).encode() if body else None,  # no body: a GET
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        return json.load(response)


for context in (2048, 8192):
    ollama("generate", {"model": MODEL, "keep_alive": 0, "stream": False})  # unload first
    reply = ollama("generate", {"model": MODEL, "prompt": "Say OK.", "stream": False,
                                "options": {"num_ctx": context, "num_predict": 3}})
    loaded = next(m for m in ollama("ps")["models"] if m["name"].startswith(MODEL))
    print(f"{context:>5,} tokens: {loaded['size_vram'] / 1e9:.2f} GB on the GPU "
          f"of {loaded['size'] / 1e9:.2f} GB, loaded in {reply['load_duration'] / 1e9:.1f} s")
ollama("generate", {"model": MODEL, "keep_alive": 0, "stream": False})  # free the memory again
```

```text
2,048 tokens: 2.87 GB on the GPU of 2.87 GB, loaded in 1.8 s
8,192 tokens: 3.87 GB on the GPU of 3.87 GB, loaded in 1.7 s
```

Load times vary a little from run to run. `num_ctx` is Ollama's name for the window size and
`keep_alive: 0` unloads the model, which a later section covers. If `size_vram` is less than
`size`, part of the model did not fit on the card, which is the next section.

## The GPU, the CPU and the model that half fits

Why a graphics card at all? The decode step from the second guide is one pass through every
layer for every token written, and that pass reads every weight. The arithmetic per weight is
small, so **the speed of writing is set mostly by how fast the memory holding the weights can be
read**. Guides to serving models from
[NVIDIA](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/)
and [Databricks](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices)
both describe decoding as limited by memory speed (bandwidth) rather than by arithmetic.

The table of Qwen3 1.7B builds shows it. Multiply each file size by its tokens per second and you
get roughly how many bytes of weights the card read each second: 4.1 GB × 145, 2.2 GB × 247 and
1.4 GB × 325 all come to between 450 and 600 GB/s. A graphics card's own memory, called
**VRAM**, is built for that kind of speed. A computer's main memory delivers roughly 50 to
100 GB/s on a typical desktop or laptop. So the same model writes several times faster from
VRAM, whatever the processor.

When a model does not fit in VRAM, runners such as Ollama split it: some layers go on the card
and the rest stay in main memory and run on the CPU. This is called **partial offload**. Ollama
does it without asking, and `ollama ps` shows it in the `PROCESSOR` column:

```text
NAME                             ID              SIZE      PROCESSOR    CONTEXT    UNTIL
slop-qwen3-4b-instruct:latest    73cb33de900a    3.9 GB    100% GPU     8192       14 seconds from now
```

`100% GPU` is what you want. Something like `48%/52% CPU/GPU` means part of the model is in main
memory. Every token still passes through every layer in order, so the time per token is the GPU
part plus the CPU part, and the slow part dominates. A worked example with round numbers: 5 GB
of weights, VRAM read at 500 GB/s, main memory at 60 GB/s.

| Share on the card | Time per token | Tokens per second |
|---|---|---|
| all of it | 5 GB ÷ 500 GB/s = 10 ms | 100 |
| three quarters | 7.5 ms + 1.25 GB ÷ 60 GB/s = 28 ms | 35 |
| half | 5 ms + 42 ms = 47 ms | 21 |
| none (CPU only) | 5 GB ÷ 60 GB/s = 83 ms | 12 |

A quarter of the model in main memory costs about two thirds of the speed. One set of
measurements on a laptop, with a 5 GB budget, shows the same shape: an 8-billion-parameter model
in its 4-bit build (about 5 GB of weights) wrote about 31 tokens per second with 28 of its 36
layers on the card, 22 with 24 layers, and 12.7 on the CPU alone. The 4-billion-parameter model,
entirely on the card, wrote about 140. The offloaded runs also kept the CPU busy for every
request.

An analogy: a trip of 100 km on a motorway at 100 km/h plus 25 km on a gravel track at 12 km/h.
The motorway takes an hour; the short gravel stretch takes two. It breaks down in one way that
makes the real case worse: on a trip you might find another route, but every token must go
through every layer, in order.

So the practical rule: **a smaller model, a lower-bit build or a shorter window that fits
entirely on the card usually beats a bigger model that spills.** A model on the CPU alone does
run, and that is fine for trying one out. For real work, such as scoring a model on a few
hundred test questions (an **eval**) or a program that makes dozens of model calls for one task,
a tenfold slowdown and a busy CPU are a different product.

## Loading, keeping and juggling models

**Loading** a model means copying its weights from disk into VRAM and reserving its cache. For
the course's chat model, the first call after it was unloaded took 1.56 s, of which 1.50 s was
loading; the next call took 0.13 s. (That was with the file already in the operating system's
disk cache; from a cold disk it takes longer.)

So servers keep a model loaded after use. Ollama keeps each model for 5 minutes after its last
request, then frees the memory. You can change that per request with `keep_alive` (`0` unloads
it straight after the reply), for the whole server with `OLLAMA_KEEP_ALIVE`, or unload a model
now with `ollama stop <model>`.

The real budget problem is that an application rarely needs one model. A system that answers from
documents uses an embedding model (one that turns text into numbers that can be searched) to find
the passages and a chat model to answer; an eval adds a judge model to grade the answers; a safety
check may add a classifier. Each loaded model brings its own weights and its own cache, and the card
may also be drawing your desktop or running another program's model. The budget is the sum of
everything loaded at once.

When a new model does not fit next to the ones already loaded, Ollama waits and unloads idle
models to make room. That keeps it correct, but consider an eval that alternates two models that
cannot fit together: an answer model and a judge model, 200 questions, one call to each per
question. Every call unloads one model and loads the other: 400 loads at about 1.5 s each is ten
minutes spent copying weights. The fixes come from this guide: run all the answers first and
then all the grading, give one model a smaller window or a smaller build, or use one model for
both jobs so that only one copy is loaded.

### Speed, in the words you will see

- **Tokens per second** usually means writing speed (decode). Reading speed (prefill) is
  quoted separately and is many times higher: 6,393 tokens per second for the 4,310-token
  prompt above.
- **Time to first token** is how long before the first word appears: loading time if the model
  was not loaded, plus reading the prompt. It is what makes an app feel slow to start.
- **Total time** is roughly time to first token plus tokens written divided by writing speed.

## Common misconceptions

**"The file size is the memory it needs."** The file is the weights. Loaded, the model also
needs its cache, which grows with the window, plus working space. The course's 2.5 GB file
took between 2.9 and 4.5 GB depending on one setting.

**"The context window is a free setting."** The cache for the whole window is reserved when the
model loads, whether or not you send that much text: about 147 KB per token for Qwen3 4B, and
38.7 GB at its trained maximum. A fuller window also makes each new token slower.

**"Quantization ruins a model."** At 8 bits the difference is hard to find, and the common 4-bit
builds keep most of the quality: about 3% higher perplexity on Llama 3 8B, and the same next
token roughly nine times in ten. Below 4 bits the loss grows fast.

**"Quantization costs nothing."** It costs something you can measure, and more for some models
than others. A handful of questions will not show it, because borderline answers
tip both ways. Compare builds on a real eval before you trust either.

**"It runs on the CPU, so the GPU is optional."** It runs, about ten times slower, with the CPU
busy for every request. A model that is three quarters on the card is closer to the CPU's speed
than to the card's.

## Check yourself

1. You download an 8-billion-parameter model as `Q8_0`. Roughly how big is the file, and why is
   it not 8.0 GB?

   <details><summary>Answer</summary>

   About 8.5 GB. `Q8_0` stores 8 bits per weight plus one 16-bit scale per block of 32 weights,
   which is 8.5 bits per weight: 8 billion × 8.5 ÷ 8 = 8.5 GB.

   </details>

2. Why is the 4-bit build of Qwen3 4B 2.5 GB, not 4.02 billion × 4 ÷ 8 = 2.0 GB?

   <details><summary>Answer</summary>

   Two reasons. `Q4_K` costs 4.5 bits per weight, because the block scales take space too. And
   `Q4_K_M` keeps 22% of the weights in `Q6_K` at 6.56 bits. The average is 4.95 bits, and
   4.02 billion × 4.95 ÷ 8 = 2.49 GB.

   </details>

3. You raise Qwen3 4B's window from 8,192 to 32,768 tokens. It has 36 layers, 8 key-value heads
   and a head size of 128, and the cache is stored at 16 bits. How much more memory does it
   need? Does it still fit a 5 GB budget?

   <details><summary>Answer</summary>

   147,456 bytes per token × 24,576 more tokens = 3.62 GB more. 3.87 + 3.62 = 7.5 GB, which
   does not fit. Before you buy a bigger card, ask whether the task needs 32,768 tokens.

   </details>

4. Model A has 32 layers and 32 key-value heads; model B has 36 layers and 8 key-value heads.
   Both use a head size of 128 and have weights of about the same size. Which needs more memory
   at 8,192 tokens, and by how much?

   <details><summary>Answer</summary>

   A: 2 × 32 × 32 × 128 × 2 = 524,288 bytes per token, 4.3 GB at 8,192 tokens. B: 147,456
   bytes per token, 1.21 GB. A needs about 3.1 GB more, because B shares its keys and values
   between query heads (grouped-query attention).

   </details>

5. `ollama ps` shows `25%/75% CPU/GPU` for your model. What happens to its writing speed, and
   what can you do?

   <details><summary>Answer</summary>

   It drops sharply, to roughly a third of the full-card speed in the worked example, and the
   CPU is busy for every request. Every token passes through every layer, and the quarter in
   main memory is read several times more slowly, so it dominates the time. Make it fit: a
   smaller window, a lower-bit build, a smaller model, or unload whatever else is using the
   card.

   </details>

6. You ask a `Q4_K_M` and a `Q8_0` build the same ten questions and both get nine right. Can you
   conclude that 4-bit costs nothing on your task?

   <details><summary>Answer</summary>

   No. Ten questions cannot detect a difference of a few percent, and borderline answers tip
   both ways: in the measurement above, the 16-bit build scored lower than both quantized ones.
   You need a few hundred questions and a paired comparison of the two builds.

   </details>

7. Why does the KV cache exist, and what would generation be like without it?

   <details><summary>Answer</summary>

   Each token's keys and values in each layer never change once computed, because tokens only
   look back. Keeping them means each new token computes only its own. Without the cache, every
   new token would run the whole text so far through every layer again, so each token would be
   slower than the last.

   </details>

8. An eval alternates between a chat model and a judge model that need 3.9 GB each, on a card
   with 5 GB free for models. What happens, and name two fixes.

   <details><summary>Answer</summary>

   Only one fits at a time, so Ollama unloads one to load the other, and every call pays about
   1.5 s of loading. Fixes: run all the answers, then all the grading; shrink one model's window
   or build until both fit; use one model for both roles.

   </details>

## Go deeper

- [Attention in transformers, step-by-step](https://www.youtube.com/watch?v=eMlx5fFNoYc),
  3Blue1Brown (video, 26 minutes). Queries, keys and values animated. Watch it first if you
  think in pictures.
- [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/), Jay Alammar. A
  text-generating transformer drawn layer by layer, including how attention only looks back.
  For readers who want the mechanism with diagrams and no code.
- [Understanding and Coding the KV Cache in LLMs from Scratch](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms),
  Sebastian Raschka (2025). Figures of generation with and without the cache, then a PyTorch
  implementation. For engineers who want to write one.
- [A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization),
  Maarten Grootendorst (2024). Number formats, scales, outliers, GPTQ and GGUF in over 50
  figures. The best next read on quantization.
- [llama.cpp perplexity scoreboard](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md).
  Size, perplexity and next-token agreement for every GGUF format on Llama 3 8B, and how to
  measure them yourself. For choosing a build.
- [The case for 4-bit precision](https://arxiv.org/abs/2212.09720), Tim Dettmers and Luke
  Zettlemoyer (2022). The study behind "a bigger model at 4 bits beats a smaller one at 16". The
  abstract and first figure carry the result.
- ["Give Me BF16 or Give Me Death"? Accuracy-Performance Trade-Offs in LLM Quantization](https://arxiv.org/abs/2411.02355),
  Kurtic et al. (2024). 8-bit and 4-bit models scored on real benchmarks, with speed measured
  too. For anyone deciding whether to trust a quantized model in production.
- [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/), kipply
  (2022). The KV-cache formula and the memory-bandwidth argument, worked with numbers. For
  engineers who like estimates on the back of an envelope.
- [Ollama FAQ](https://docs.ollama.com/faq). The `PROCESSOR` column, `keep_alive`, how many
  models stay loaded, parallel requests and cache quantization. Keep it open while you
  experiment.
- [LLM Inference Performance Engineering: Best Practices](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices),
  Databricks. Time to first token, time per output token and why decoding is limited by memory,
  from the point of view of serving many users. For later, when one user becomes many.

## Try it here

- `ollama ps` shows what is loaded, how big it is and the `PROCESSOR` split;
  `ollama show --verbose slop-qwen3-4b-instruct` shows the quantization, `block_count`,
  `head_count_kv` and `key_length`. Do the worked sum for the course's other models.
- `./slop vram` does the same sum for every model the course is configured to load, shows it
  next to what is loaded now, and checks it against a memory budget.
- The field guide's [Running local models on a VRAM budget](../field-guide/vram-budget.md) is
  the reference for the settings the course uses and how to debug a model that does not fit.
- [Lab 05](../labs/05-model-based-safety-classifier.md) adds a third model and has you check that
  everything still fits; [lab 12](../labs/12-vram-budget-bigger-model.md) swaps the 4B model for
  an 8B one partly on the CPU and measures what the extra quality costs in speed.
- To repeat the 4-bit against 8-bit comparison, run `ollama pull qwen3:1.7b` and
  `ollama pull qwen3:1.7b-q8_0` (1.4 and 2.2 GB), ask both builds the same questions at
  temperature 0, and unload one before loading the other if the card is shared.
