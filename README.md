## Hi there 👋

# Aatman Soni

Document AI, retrieval, and LLM inference — mostly the parts that break after
the model has already done its job.

### [doc_tree](https://github.com/Aatman09/doc_tree) — turning flat OCR output back into a document

PaddleOCR-VL tells you *where* things are on a page. It does not tell you *what
owns what*, so you get a reading-ordered list of blocks with no notion that
`3.2.2 Multi-Head Attention` sits inside `3.2 Attention`. Everything downstream
suffers for it: chunkers slice sections in half, figures lose the section they
belong to, generated markdown is a wall of flat `#` headings.

`doc_tree` reconstructs the hierarchy with no ML — heading-type detection,
dotted-number parsing, and a stack, O(n). The interesting parts are the failure
modes it handles: level clamping, so one OCR misread of `1.1.1.1.1` can't create
an absurdly deep tree and a partial extraction still roots at level 1; and
excluding running page furniture from section bodies, after a running header
attached itself to *List of Figures* across a chapter divider and dragged that
section's bbox onto the next chapter's page.

### [gpt2-inference-engine](https://github.com/Aatman09/gpt2-inference-engine) — a chat app built to prove its own inference engine

GPT-2 trained from scratch on FineWeb, then served through a KV cache written by
hand instead of a serving framework. Writing the cache yourself is how you find
the two things that quietly break it: `is_causal` must be true only during
prefill (`q.shape[2] == k.shape[2]`), since a lone decode query needs no mask,
and position IDs have to continue from `past_length` or `wpe` resets to zero and
the model forgets where it is.

The rest of the app exists to make that engine provable rather than claimed.
Tokens stream over SSE with live tokens/sec, time-to-first-token and peak memory
per reply, and a toggle turns the cache off mid-session so the difference is
something you watch instead of something you're told. Underneath: a
model-agnostic `Engine` interface so the hand-written GPT-2 and off-the-shelf
instruct models (Qwen2.5-0.5B, SmolLM2-360M) swap behind one API, Postgres-backed
multi-user conversations, JWT auth plus a hand-rolled Google OAuth flow, and a
single-container EC2 deploy with nginx and GitHub Actions.

### [pdfbench](https://github.com/Aatman09/pdfbench) — measuring extraction tools instead of guessing

Runs PaddleOCR-VL 1.5/1.6, MinerU, Docling, Granite Docling and OpenDataLoader
over the same PDFs and reports coverage, success rate and runtime side by side.
PaddleOCR and the torch-based tools depend on conflicting CUDA versions and
cannot share an environment, so the harness runs the same CLI under two
interpreters. That result is what picked the production extraction tool.

### Open source

- **[jax-ml/bonsai](https://github.com/jax-ml/bonsai)** — merged: [ConvNeXt implementation](https://github.com/jax-ml/bonsai/pull/69), [interpolation code](https://github.com/jax-ml/bonsai/pull/59), [dataclass-based tutorial config](https://github.com/jax-ml/bonsai/pull/119)
- **[sgl-project/sglang](https://github.com/sgl-project/sglang/pull/34137)** — router bucket range config parsing, validation and selection *(open)*
- **[huggingface/transformers](https://github.com/huggingface/transformers/pull/44154)** — refactored VITS to the standardized output collection interface *(open)*

Also:[Jax_TinyGPT_from_scratch](https://github.com/Aatman09/Jax_TinyGPT_from_scratch).

[LinkedIn](https://www.linkedin.com/in/aatman-soni-045505285/) · [@Aatman09](https://x.com/Aatman09)
