# Supply chain and governance: what you install, what you load, and what you owe the people who use it

## The concept

An AI application is mostly other people's work: a few hundred Python packages, model weights
from a registry or a hub, container base images, CI actions. Supply-chain security is knowing
exactly which bytes of that you run, and making sure they are the bytes you meant. Governance
is writing down what you ship and what it is for, because a law, a customer or your future
self will ask. Both come down to one habit: record what you ship, and make every install and
every load check the record.

### Packages: a lock with hashes, enforced

A lock file pins every package in the dependency tree, direct and transitive, to one version,
and records a sha256 for every file that version can install (the sdist and each wheel).
`uv.lock` does both. On install, uv computes the hash of each downloaded archive and refuses
one that does not match: change one character of a wheel's hash in `uv.lock` and
`uv sync --locked` stops with "Hash mismatch", the expected and the computed digest side by
side. pip does the same in hash-checking mode, `pip install --require-hashes -r
requirements.txt`, where every line must be pinned with `==` and carry `--hash=sha256:...`;
`uv export --format requirements.txt` writes such a file from the lock.

Whether the lock is enforced depends on the command, not on the file:

| Command | When `pyproject.toml` and `uv.lock` disagree | Hashes checked |
|---|---|---|
| `uv sync` | resolves again and rewrites `uv.lock`, without asking | against the new lock |
| `uv sync --locked` | fails | yes |
| `uv sync --frozen` | installs the lock as it is; the change in `pyproject.toml` is ignored | yes |
| `pip install -r requirements.txt` | (no lock) | only with `--require-hashes` or a `--hash` on a line |

A hash pins bytes, not trust. It protects against a file swapped after you locked (a
compromised mirror or proxy, a tampered cache, a man in the middle) and against a new release
being picked up because nobody re-locked. It does nothing when the version you locked was
already malicious. In March 2026, litellm 1.82.7 and 1.82.8 were published to PyPI with a
leaked publishing token; a project that re-locked that day locked the backdoor, hashes and
all. The defences for that case sit before the lock: a cooldown (refuse releases younger
than a few days, `uv lock --exclude-newer "7 days"`, which is long enough for most malicious
releases to be reported and pulled), exact pins so upgrades are deliberate, and reading what
changed in the upgrades you take.

### Audits: known vulnerabilities in the locked versions

An audit compares the locked versions against a vulnerability database. `uv audit` reads
`uv.lock` and asks OSV (the open database that aggregates the GitHub advisories, PyPA's and
others), with text, JSON or SARIF output; `pip-audit` (PyPA) does the same for an installed
environment or a requirements file. Each finding names an advisory id (GHSA-..., PYSEC-...,
with CVE aliases), the affected version and the versions that fix it. `uv audit` also reports
adverse project statuses, the markers an index can put on a project (archived, deprecated,
quarantined).

The audit is the start of the work, not the result. A refreshed AI stack often shows dozens of
findings, most of them in transitive packages, and each needs a decision:

- **Is the vulnerable code reachable?** A denial of service in an HTTP server's multipart
  parser matters to an app that runs that server, not to one that only uses the package's
  client.
- **Is there a fixed version, and does the resolver allow it?** The fix is often blocked by a
  cap another package puts on the same dependency, which is a refresh problem (lab 20's first
  part), not a one-line bump.
- **What do you record?** Upgrade, or ignore with a reason, an owner and an expiry:
  `uv audit --ignore <id>` silences one advisory for good, `--ignore-until-fixed <id>` only
  until a fixed version exists. An ignore list without reasons is a list of things nobody
  looked at.

An audit only knows what has been reported. A malicious release is in OSV (as a `MAL-` entry)
once someone has found it, which is after the people who installed it in the first hours.

### Code that runs before yours: `.pth` files

At every interpreter start, the `site` module reads each `*.pth` file in site-packages. A line
that names a directory is added to `sys.path`; a line that starts with `import` followed by a
space or a tab is executed. That is how editable installs, virtualenv's own setup,
setuptools' distutils shim and coverage's subprocess measurement hook into Python, and it is
how litellm 1.82.8 ran its payload: a `litellm_init.pth` that executed on every `python`
start in that environment, whether or not anything imported `litellm`. 1.82.7 had the payload
in the proxy module, where it ran only on import; the `.pth` made installing the package
enough.

So a scan of site-packages for `.pth` files with executable lines, against an allow-list
recorded from a known-clean environment (file name and content hash), catches the mechanism
rather than the one incident. `python -S` starts without `site` and shows whether a behaviour
comes from a `.pth`. Do not confuse these with PyTorch checkpoints, which also often end in
`.pth` and are a different problem (below).

### Pins that cannot move: actions and images by digest

A tag (`v4`, `v7.0.1`) or a branch is a pointer the repository owner can move. In March 2025
the tags of the `tj-actions/changed-files` GitHub Action were repointed to a malicious commit
that printed CI secrets into the build logs, and every workflow that used the action by tag
ran it. A full 40-character commit SHA cannot be repointed. The convention is the SHA with
the human version in a comment (`actions/checkout@<sha> # v7.0.1`), updated by Dependabot or
Renovate, which understand that form. Container images are the same: `python:3.12-slim` is a
tag, `python:3.12-slim@sha256:...` a digest. Pinning makes an update a reviewed change; it
does not make the pinned version safe, and a job that holds secrets should still get the
fewest permissions it needs.

### Model artifacts: formats, digests and licences

Weights are files, and the format decides what loading them can do.

- **Pickle** (`.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl`, joblib dumps of scikit-learn models)
  is Python's object serialisation, and unpickling calls whatever callables the file names:
  loading one is running its author's code. PyTorch's `torch.save` writes a zip with a pickle
  inside. `torch.load` restricts the unpickler to tensors and allow-listed types by default
  since PyTorch 2.6 (`weights_only=True`); before that the default ran anything, and the
  restriction itself was bypassable in versions up to 2.5.1 (CVE-2025-32434). Scanners such as
  picklescan read the opcodes for dangerous imports, and have been evaded (models that hid
  pickles in other archive formats were found on Hugging Face in 2025).
- **safetensors** is a JSON header (dtype, shape and byte offsets per tensor) followed by the
  raw tensor bytes. There is nothing to execute; the loader only copies bytes.
- **GGUF**, what Ollama and llama.cpp load, is the same idea: a magic number, metadata,
  tensor descriptions, tensor data. It carries the chat template the server renders, so a
  hostile template can change how every prompt is framed, and parsers have had memory-safety
  bugs; it does not carry code.
- **ONNX** (fastembed's models) is a protobuf graph of standard operators; custom operators
  need a library loaded on purpose.
- **Code next to the weights** is a separate risk: `trust_remote_code=True` in transformers
  runs the repository's Python modelling files.

A refusal policy is short: load safetensors, GGUF and ONNX; refuse pickle formats, or load
them only with `weights_only=True` on a current PyTorch; never `trust_remote_code` without
reading the code at a pinned revision. Check the bytes, not the name: a safetensors file
starts with an 8-byte little-endian header length followed by `{`, a GGUF file with `GGUF`, a
PyTorch zip with `PK`, and a raw pickle of protocol 2 or later with the byte `0x80`.

Provenance is a digest plus where it came from:

- **Ollama** stores every layer of a model as a content-addressed blob (`sha256-<hex>` under
  its models directory) and checks the digest on pull. A tag such as `qwen3:4b-instruct` is a
  name for a manifest, and the publisher can push a new manifest under the same name. The
  manifest's digest is in `/api/tags`; the weights blob's digest is in the FROM line of the
  `modelfile` that `/api/show` returns (`ollama show --modelfile <tag>`).
- **Hugging Face**: a repository's files are versioned by git commit, and a large file's LFS
  pointer holds the sha256 of its content (`HfApi().model_info(repo, files_metadata=True)`
  lists it per file). Pin `revision=` to a commit SHA, not `main`, and pass
  `use_safetensors=True` to `from_pretrained` so a repository with only pickle weights fails
  instead of loading them.
- **Licences** travel with the weights. Qwen3 and nomic-embed-text are Apache 2.0; Meta's
  Llama models, Llama Guard included, come under a community licence with an acceptable-use
  policy and naming and attribution terms for derivatives; Gemma has its own terms of use.
  "Open weights" is not "open source", and a fine-tuned model inherits its base model's terms.
  Ollama returns the licence text in the `license` field of `/api/show`.

### Model cards and data sheets

A model card (Mitchell et al., "Model Cards for Model Reporting", 2019) is the short document
that ships with a model: what it is (base model and revision, format, digest, licence), what
it is for and not for, the training data and where it came from, the evaluation (data,
metrics, results with intervals, and the slices where it does worse), limits and risks, and
how to reproduce it. Hugging Face model cards put the machine-readable part in YAML front
matter (`license`, `base_model`, `datasets`, and `model-index` for evaluation results). A
data sheet (Gebru et al., "Datasheets for Datasets") does the same for a dataset: who made it,
from what, with what consent, what was removed, and what it should not be used for.

The useful test of a card is traceability: every number in it can be traced to the
experiment record that produced it (the run, its commit, its settings, its dataset version),
and every data source to where it came from and the terms it was collected under. A card
with a number nobody can reproduce is marketing.

### Governance for builders: the EU AI Act, NIST AI RMF and ISO/IEC 42001

Last checked: 2026-11-19, against the Regulation's text (Regulation (EU) 2024/1689, as
amended by the Digital Omnibus on AI, Regulation (EU) 2026/1744) and the Commission's
guidance. Dates and guidance move; re-check before relying on any of this, and treat it as an
engineer's map, not legal advice.

The EU AI Act sorts obligations by role and by risk. A **provider** develops an AI system or
a general-purpose AI (GPAI) model, or has one developed, and places it on the market or puts
it into service under its own name, paid or free (Article 3(3)). A **deployer** uses an AI
system under its authority (Article 3(4)); a person using one for purely personal,
non-professional purposes has no deployer duties (Article 2(10)).

**Article 50, transparency, applies from 2 August 2026** to every AI system in its scope,
whatever its risk class:

- Providers of a system that interacts directly with people must design it so that people
  are told they are dealing with an AI system, unless that is obvious to a reasonably
  well-informed person from the context (50(1)).
- Providers of a system that generates synthetic audio, images, video or text must mark the
  output in a machine-readable format so it can be detected as AI-generated, with an
  exception for systems that only assist standard editing or do not substantially change the
  input (50(2)). Systems already on the market before 2 August 2026 have until 2 December
  2026 for the marking.
- Deployers of emotion recognition or biometric categorisation must inform the people exposed
  (50(3)); deployers who publish deep fakes, or AI-generated text meant to inform the public on
  matters of public interest without human editorial responsibility, must disclose it (50(4)).
- The information has to be clear and given at the latest at the first interaction (50(5)).
  The Commission's guidelines on these obligations date from July 2026. Fines for breaching
  Article 50 reach 15 million euros or 3 % of worldwide turnover (Article 99(4)).

The exemption for software under a free and open-source licence (Article 2(12)) does not
cover Article 50, prohibited practices or high-risk systems. Whether a hobby repository is
"placed on the market" at all turns on whether it is made available in the course of a
commercial activity; a company that runs the same code for its staff or customers is putting
it into service.

**High-risk systems** are the ones listed in Annex III (among them: recruitment and the
evaluation of candidates, access to and assessment in education, credit scoring) or built
into products under Annex I. They carry the heavy duties: risk management, data governance,
technical documentation, logging, human oversight, accuracy and robustness, a conformity
assessment and registration. After the Digital Omnibus these apply from 2 December 2027 for
Annex III and 2 August 2028 for Annex I. Risk follows the intended purpose: the same grading
code is a practice tool when a learner runs it on their own answers and an Annex III system
when an employer uses it to filter applicants.

**Fine-tuning and the provider role.** Obligations for GPAI model providers have applied since
2 August 2025: technical documentation, information for downstream providers, a copyright
policy and a public summary of the training data on the Commission's template (open-source
GPAI models are exempt from the first two unless they carry systemic risk). The Commission's
GPAI guidelines treat someone who modifies a GPAI model as the provider of the modified model
only when the modification uses more than about a third of the compute that trained the
original, and then only for the modification. A LoRA run on a few thousand examples is many
orders of magnitude below that. What fine-tuning does make you, once you put the result into
service under your name, is the provider of the AI system built on it, with Article 50's
duties and, if the purpose is in Annex III, the high-risk ones; Article 25 also makes anyone
who puts their name on a high-risk system, substantially modifies it or changes its purpose
into a high-risk one its provider.

**NIST AI RMF and ISO/IEC 42001** are not laws. The NIST AI Risk Management Framework 1.0 (NIST
AI 100-1, January 2023) is a voluntary US framework of four functions: Govern (policies,
roles, accountability), Map (context, intended use, impacts), Measure (evaluate and track
risks) and Manage (prioritise, treat, monitor). Its Generative AI Profile (NIST AI 600-1, July
2024) lists twelve risks specific to generative AI, among them confabulation, information
security, intellectual property and "value chain and component integration", which is this
page's first half. ISO/IEC 42001:2023 specifies an AI management system: the organisation-level
policies, risk and impact assessments, controls (its Annex A), internal audit and management
review that an accredited body can certify, in the style of ISO 27001. A team uses the NIST
framework to organise its risk work, 42001 to prove to customers that the work is a
maintained system, and the AI Act because it is the law where its users are.

## Where this repo uses it

- **The lock.** `pyproject.toml` pins every framework, the model SDKs and the OpenTelemetry
  packages exactly and leaves a few stable libraries on lower bounds; `uv.lock` holds the
  whole resolution with a sha256 per file. CI installs uv itself by hash and then the project
  with `uv sync --locked`, the `Dockerfile` installs with `uv sync --frozen --no-dev`, and
  every uv command `make` runs is locked (`UV_LOCKED=1`). [docs/supply-chain.md](../supply-chain.md)
  lists every install path and what it checks.
- **CI.** `.github/workflows/ci.yml` pins each action to a commit SHA with the version in a
  comment, sets `permissions: contents: read` for the whole workflow, and checks out with
  `persist-credentials: false`, so no step can push with the job's token. Review
  exercise 12 is a review of a CI change.
- **Images.** The `Dockerfile` takes both the Python base image and the uv image by tag and
  digest (`ARG PYTHON_IMAGE=python:...@sha256:...`).
- **Models.** `ollama/slop-qwen3-4b-instruct.Modelfile` and its two siblings derive the
  app's tags from base tags pulled by name (`FROM qwen3:4b-instruct`), and `make models` runs
  `ollama pull` and `ollama create` for each. The weights are GGUF throughout. The BM25 model
  for hybrid search (`src/slop_academy/store/embeddings.py:FastEmbedBM25`) is downloaded once
  from Hugging Face by fastembed into the user's cache.
- **Model metadata.** `src/slop_academy/ollama_api.py:OllamaClient.tags` returns each
  `/api/tags` entry whole (the manifest digest, the size, the format and quantization), and
  `src/slop_academy/ollama_api.py:OllamaClient.show` the `/api/show` payload with the
  `license` text and the `modelfile`.
- **Experiment records.** `src/slop_academy/evals/experiments.py:experiment_record` writes
  the commit, the dirty flag, the effective settings and the dataset versions next to every
  run. The settings name the models by tag (`chat_model`, `judge_model`, `embed_model`,
  `guard_model`).
- **Threat model.** The [security model](../security-model.md) lists "a tampered model from
  a registry, or a dependency release with a payload" under its trust boundary for Ollama and
  the providers; the LiteLLM incident is told in
  [Guardrails and safety](guardrails-and-safety.md#the-litellm-supply-chain-incident).
- **Training data.** [Lab 46](../labs/46-fine-tune-the-grader.md) fine-tunes a grader on the
  screener's recorded grades, merges the adapter into safetensors and converts it to GGUF:
  the one model in the course whose card, data sheet and licence position are yours to write.
  [Lab 20](../labs/20-dependency-refresh.md)'s part 2 is where all of the above gets checked.

## Trade-offs and alternatives

- **`--locked` against `--frozen` in CI.** `--locked` also fails when someone edited
  `pyproject.toml` without re-locking, which is what a CI check should catch; `--frozen` is
  for a build that must not resolve at all (a container layer that copies only the lock and
  the project file). Both check hashes.
- **A cooldown against speed.** Waiting a week before taking a release keeps most malicious
  releases out and delays security fixes by the same week. Exempt a package by name when a
  fix is urgent (`--exclude-newer-package`), and say so in the commit.
- **Pins against patches.** Exact pins plus a lock mean nothing changes without a commit,
  and also that no fix arrives without one. That is only safe with a scheduled refresh and an
  audit in CI.
- **uv audit or pip-audit.** `uv audit` reads the lock, so it audits what you would install
  without building an environment; `pip-audit` audits what an environment has,
  which is what is actually running. Run the first in CI on the lock, the second where the
  lock is not the whole story (an image with system packages, a lab's own environment).
- **Scanning pickles against refusing them.** A scanner is a deny-list of known dangerous
  imports and has been evaded; refusing the format is an allow-list. Convert a model you
  need from a pickle checkpoint to safetensors once, in a throwaway environment, and record
  both digests.
- **Ollama tags against pulling GGUF files yourself.** Pulling from the Ollama registry is
  convenient and checks digests, but a tag can move. Downloading a GGUF from a Hugging Face
  revision you pinned and creating the tag from it (`FROM ./model.gguf`) pins the bytes, at
  the cost of doing the conversion and quantization choice yourself.
- **A model card in the repository or in a registry.** In the repository it is reviewed
  with the code that produced its numbers; in a registry (the Hugging Face Hub, an internal
  model registry) it travels with the weights. A model you publish needs the second, built
  from the first.

## Common mistakes

- **Treating the lock as a guarantee while installing with a command that rewrites it.**
  Plain `uv sync` after an edit to `pyproject.toml` re-resolves silently; the hashes it then
  checks are the new ones.
- **Re-locking on release day.** The LiteLLM versions stayed on PyPI until someone noticed
  and reported them. A lock taken in that window carries the backdoor with valid hashes.
- **Allow-listing the `.pth` files an environment has today.** If the environment is already
  compromised, the baseline includes the payload. Record the allow-list from a fresh
  environment built from a reviewed lock, with each file's hash, not only its name.
- **Calling a PyTorch checkpoint safe because of its extension.** `.pth` and `.bin` say
  nothing; the bytes do. And a `torch.load` call without `weights_only=True` on an old
  PyTorch runs the file.
- **Recording a tag instead of a digest.** `qwen3:4b-instruct` today and in three months can
  be different weights. An experiment record or a model card that names only the tag cannot
  say which ones were measured.
- **"Open weights" read as "no conditions".** The Llama community licence has an
  acceptable-use policy and naming rules for derivatives; a fine-tune inherits its base
  model's terms, and the training data has terms of its own.
- **A model card written from memory.** Numbers without the run that produced them, without
  intervals, or from an older version of the model. Generate the numbers from the records and
  cite the run.
- **Assuming open source exempts you from Article 50.** The free and open-source exemption
  explicitly leaves out Article 50; a chat interface that does not say it is an AI is a
  finding even in an open-source product, once it is put into service.
- **Classifying a system by its code instead of its purpose.** The screener's grader is not
  high-risk because of what it computes; it would become high-risk by being used to evaluate
  job candidates.
- **An ignore list without reasons or expiry.** `--ignore` with no note becomes permanent,
  and the next person cannot tell a reviewed exception from a silenced alarm.

## How to debug it

- **"Hash mismatch" on install.** Something served different bytes for a file the lock
  pinned: a proxy or mirror, a corrupted cache (`uv cache clean <package>` and retry), or a
  real substitution. Never edit the hash in the lock to match; re-lock that package on
  purpose (`uv lock --upgrade-package <name>`) and read the diff.
- **Did the lock change?** `uv lock --check` exits non-zero when `uv.lock` is out of date
  with `pyproject.toml`; `git diff uv.lock` after a sync shows whether a command rewrote it.
- **What does an audit finding affect?** `uv tree --invert --package <name>` shows which of
  your dependencies pulled the package in, which tells you whether the vulnerable part can
  be reached and who has to move for the fix to resolve.
- **Is something running at startup?** List the `.pth` files in each directory of
  `python -c "import site; print(site.getsitepackages())"` and look for lines that start with
  `import`. Compare `python -c "..."` with `python -S -c "..."`: a difference in behaviour, or
  in start-up time, comes from `site`.
- **What is in a pickle without running it?** `python -m pickletools <file>` disassembles the
  opcodes without executing them; look for `GLOBAL` or `STACK_GLOBAL` naming modules such as
  `os`, `subprocess`, `builtins` or `posix`. For a PyTorch checkpoint, `unzip -l` shows the
  `data.pkl` inside.
- **Which weights does a tag hold?** `ollama show --modelfile <tag>` prints the FROM line with
  the blob digest; `/api/tags` gives the manifest digest. Compare both with what you recorded
  after every `ollama pull` or `make models`.
- **Which licence?** `ollama show --license <tag>`, or the `license` field of `/api/show`; on
  Hugging Face, the card's YAML `license` field and the LICENSE file at the revision you
  pinned.

## In production

- **SBOMs and AI-BOMs.** A software bill of materials (CycloneDX or SPDX) lists every
  component and version; CycloneDX's machine-learning BOM adds models and datasets with
  their digests and licences. Customers and regulators increasingly ask for one per release.
- **Provenance and signing.** PyPI's Trusted Publishing (OIDC from CI instead of long-lived
  tokens) removes the token a leak exposes, and its attestations (PEP 740, Sigstore) let an
  installer check that a file was built by the project's own workflow. Model signing with
  Sigstore, from OpenSSF's model-signing project, does the same for weights.
- **A private index with a quarantine.** Packages enter through a mirror that holds new
  releases for a cooldown and runs malware and licence scans, and builds can only install
  from it.
- **Automated updates that keep the pins.** Dependabot or Renovate open one reviewed pull
  request per update, SHA-pinned actions included, with a cooldown, and CI runs the audit
  and the evals on each.
- **A model registry.** Every model the product can load is registered with its digest,
  source revision, format, licence and card; the serving layer refuses anything else, and the
  registry entry links the eval runs that cleared it.
- **An AI governance process.** An inventory of AI systems with their intended purpose and
  risk class, a disclosure review for each user-facing surface, an owner for each, and a
  review date, kept as the NIST functions or ISO/IEC 42001's management system describe.

## Questions you should be able to answer

- **What does a hash in a lock file protect against, and what not?** It guarantees the
  installer gets the same bytes that were locked, so a file swapped on a mirror, a proxy or in
  a cache is refused. It does not help when the version locked was already malicious, which
  is why a cooldown and deliberate upgrades sit in front of it.
- **What is the difference between `uv sync`, `uv sync --locked` and `uv sync --frozen`?**
  Plain `uv sync` re-resolves and rewrites `uv.lock` when `pyproject.toml` changed;
  `--locked` fails in that case; `--frozen` installs the lock as it is and ignores the change.
  All three verify the hashes of what they install.
- **How did a `.pth` file make the LiteLLM backdoor worse than an ordinary malicious
  module?** Python's `site` module executes `import` lines in site-packages `.pth` files on
  every interpreter start, so with 1.82.8 the payload ran whenever any Python in that
  environment started, without anything importing `litellm`.
- **Why pin GitHub Actions to a commit SHA rather than a version tag?** A tag can be moved to
  another commit by whoever controls the repository, as happened to `tj-actions/changed-files`
  in March 2025; a full commit SHA cannot. The version goes in a comment so tools can update
  the pin through a reviewed change.
- **Why is loading a pickle checkpoint dangerous, and what makes safetensors and GGUF
  different?** Unpickling calls whatever callables the file names, so loading it runs code
  its author chose. safetensors and GGUF are a header plus raw tensor bytes; the loader parses
  data and executes nothing.
- **Is `torch.load` safe now?** Since PyTorch 2.6 it defaults to `weights_only=True`, which
  only unpickles tensors and allow-listed types; older versions defaulted to running anything,
  and the restriction was bypassable up to 2.5.1. Refusing pickle formats, or converting once
  to safetensors, is still the simpler rule.
- **What identifies an Ollama model's weights, and why is the tag not enough?** The sha256
  of the weights blob, which the FROM line of `ollama show --modelfile` names, and the
  manifest digest in `/api/tags`. A tag is a name the publisher can point at a new manifest,
  so the same tag can be different weights after the next pull.
- **What goes into a model card, and how do you know its numbers are honest?** Base model and
  revision, format, digest and licence; intended and out-of-scope uses; training data and its
  provenance; evaluation data, metrics and results with intervals; limits, risks and how to
  reproduce. Its numbers are honest when each one cites the experiment record that produced
  it and that record's commit, settings and dataset version reproduce it.
- **What does Article 50 of the EU AI Act require of a chat product, and from when?** From 2
  August 2026, the provider must make sure users are told they are interacting with an AI
  system unless it is obvious from the context, by the first interaction at the latest; a
  system that generates synthetic text, images, audio or video must also mark its output in a
  machine-readable, detectable way (systems already on the market had until 2 December 2026).
- **Does releasing an app under an open-source licence exempt it from Article 50?** No.
  Article 2(12) exempts free and open-source AI systems from most of the Act but explicitly
  not from Article 50, the prohibited practices or the high-risk rules.
- **Does fine-tuning an open-weights model with LoRA make you a GPAI model provider?** Not
  under the Commission's guidelines, which make a modifier the provider of the modified model
  only when the modification takes more than about a third of the original training compute.
  You do become the provider of any AI system you put into service with the model under your
  name, with Article 50's duties and, for an Annex III purpose, the high-risk ones.
- **When would this course's screener become a high-risk system?** When its intended purpose
  is in Annex III, for example an employer using its grades to evaluate or filter job
  candidates, or an institution using them to assess students. Used by a learner on their own
  answers, it is a practice tool. Annex III duties apply from 2 December 2027.
- **What are the NIST AI RMF and ISO/IEC 42001 for, and are they mandatory?** Neither is a
  law. The NIST AI RMF is a voluntary framework (Govern, Map, Measure, Manage) with a
  Generative AI Profile of twelve risks, used to organise risk work; ISO/IEC 42001 specifies
  a certifiable AI management system, used to show customers the work is a maintained
  process.
- **What do you do with an audit finding you cannot fix today?** Check whether the vulnerable
  code is reachable in your use, find out what blocks the fixed version (`uv tree --invert`),
  and record the decision: an ignore with the advisory id, a reason, an owner and an expiry,
  or `--ignore-until-fixed` so it returns when a fix exists.
