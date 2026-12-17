# When first-pass search is not enough: reranking, query rewriting and filters

About 30 minutes. This guide builds on
[Keyword search, hybrid search and how two rankings become one](05-keyword-and-hybrid-search.md),
which ended with a tie only a reranker could settle, and on
[How do you know it works? Evals from scratch](08-evals-from-scratch.md), whose retrieval
metrics decide which of the fixes below you keep.

## Why this matters

A help centre for a file-sharing app has 46 short articles. One of them, the release notes for
version 4.3, ends with "Business admins can now see who opened each shared link". A user asks:

> Who opened my shared link?

Embedding search puts the release notes tenth. With the usual top five going into the prompt,
the model never sees the one sentence that answers the question. Later the same user asks a
follow-up, "Does that work for whole folders too?", and the page that answers it comes back
thirtieth out of 46.

Neither is a bug in the search. The first is a passage that covers six topics and is buried
under nine pages about links. The second is a question that makes no sense without the
conversation before it. There is a fix for each, and for several other ways first-pass search
falls short: a second model that re-reads the top results, a rewritten question, a made-up
answer used as a search key, several searches instead of one, filters, sending the whole
document instead, and reusing an answer you already have.

Every one of them costs model calls, waiting time or both, and some make other questions
worse. By the end of this guide you will know what each technique fixes, what it costs, what
it breaks, and how to decide with a measurement rather than a blog post.

## The examples

Every example runs against the same 46 articles, each stored under a short name such as
`release-4-3`. Expand the block to see them; the snippets in this guide go after it in one
Python file.

<details><summary>The help centre: 46 articles</summary>

```python
docs = {
    "upload-limit": "Files up to 2 GB upload on every plan. Larger files need the Large Files add-on.",
    "upload-resume": "If your connection drops during an upload, the app resumes from the last "
                     "finished part when you are back online.",
    "upload-types": "Error E1402 means the file type is blocked, for example .exe and .bat files.",
    "upload-slow": "Uploads are slow on a weak connection. Pause other syncing to give the upload "
                   "more bandwidth.",
    "upload-folder": "To upload a whole folder, drag it onto the page; its structure is kept.",
    "trash": "Deleted files stay in the trash for 30 days, then are removed for good.",
    "trash-restore": "To restore a file from the trash, select it and choose Restore. It returns "
                     "to its original folder.",
    "trash-empty": "Emptying the trash cannot be undone by you, but on the Business plan an admin "
                   "can recover emptied items for 14 more days from the admin console.",
    "versions": "Version history keeps the last 100 versions of each file. Open a file's menu and "
                "choose Versions to go back to an earlier one.",
    "share-link": "Anyone with a share link can view the file. Turn on Require sign-in to limit "
                  "it to people in your team.",
    "share-expiry": "Share links can expire after a date you choose. Expired links show "
                    "'This link is no longer available'.",
    "share-password": "You can protect a share link with a password on the Team and Business plans.",
    "share-delete": "Deleting a file also disables every link to it.",
    "plan-personal": "The Personal plan includes 200 GB of storage for one person.",
    "plan-team": "The Team plan includes 1 TB per member, shared folders and password-protected "
                 "links.",
    "plan-business": "The Business plan adds the admin console, audit logs, single sign-on and the "
                     "Large Files add-on at no extra cost.",
    "billing-cancel": "Cancel your subscription in Settings, Billing. You keep paid features until "
                      "the end of the billing period.",
    "billing-refund": "Refunds are given within 14 days of a charge if you contact support.",
    "account-delete": "Deleting your account removes all your files after 30 days. Download "
                      "anything you want to keep first.",
    "team-delete": "Only the team owner can delete a team. Members' personal files are not "
                   "affected.",
    "2fa-on": "Turn on two-factor sign-in in Settings, Security, then scan the code with an "
              "authenticator app.",
    "2fa-lost": "Lost your phone? Sign in with one of the backup codes you saved when you turned "
                "on two-factor sign-in.",
    "sessions": "You are signed out after 30 minutes without activity. Sign in again to continue.",
    "offline": "Mark a file Available offline on your phone to open it without a connection.",
    "storage-full": "When your storage is full, new uploads fail until you delete files or "
                    "upgrade.",
    "release-4-3": "What's new in 4.3: dark mode, faster thumbnails, a redesigned settings page, "
                   "folder colours, keyboard shortcuts in the editor, and Business admins can now "
                   "see who opened each shared link.",
    "faq-mobile": "Mobile app FAQ: the app needs Android 10 or iOS 16 or later, photos back up "
                  "automatically, videos back up only on Wi-Fi unless you change it in Settings, "
                  "and the app uses about 200 MB of space.",
    "limits": "Limits: names up to 255 characters, 10,000 files per folder, 50 share links per "
              "file, 20 members on the Team plan, and 100 API requests a minute.",
    "desktop-sync": "The desktop app keeps a folder on your computer in sync with your files.",
    "search": "Search looks inside documents and PDFs as well as at file names.",
    "comments": "Add a comment to any file; people you mention get an email.",
    "api-keys": "Create an API key in Settings, Developer. Keys can be limited to one folder.",
    "photos": "Photos are sorted by the date they were taken, not the date they were uploaded.",
    "link-copy": "To copy a share link, open the file's menu and choose Copy link.",
    "link-folder": "You can share a whole folder with one link; new files added later are "
                   "included.",
    "link-edit": "Links are view-only by default. Choose Can edit to let people change the file.",
    "link-email": "Send a link by email from the Share dialog; the people you add get a message.",
    "link-revoke": "To stop a link from working, open Share and choose Remove link.",
    "link-preview": "People who open a link see a preview and can download the file unless you "
                    "turn downloads off.",
    "link-list": "See every link you have shared under Shared, Links, newest first.",
    "link-guest": "Guests who open a link do not need an account.",
    "link-short": "Share links are short and work in any browser.",
    "link-qr": "Show a QR code for any link so people can open it on their phone.",
    "plan-change": "Change your plan in Settings, Billing. The new price starts with your next "
                   "bill.",
    "plan-trial": "Try the Business plan free for 14 days. No card is needed.",
    "plan-students": "Students get the Personal plan at half price with a school email address.",
}
```

</details>

The snippets need Ollama with the course's models (`make models`) and run from the checkout with
`uv run python`. The reranker downloads a small model, about 80 MB, the first time.

## Retrieve wide, then rerank

### Two ways to compare a question with a passage

Here are four of the articles, scored against "Who opened my shared link?" in two ways:

```python
import numpy as np
import ollama
from fastembed.rerank.cross_encoder import TextCrossEncoder


def embed(texts, prefix):
    resp = ollama.embed(model="slop-nomic-embed-text", input=[prefix + t for t in texts])
    return np.array(resp.embeddings)


reranker = TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2")
question = "Who opened my shared link?"
passages = [docs[n] for n in ["share-link", "share-password", "link-email", "release-4-3"]]

cosines = embed(passages, "search_document: ") @ embed([question], "search_query: ")[0]
pair_scores = list(reranker.rerank(question, passages))
for text, cos, pair in zip(passages, cosines, pair_scores):
    print(f"cosine {cos:.3f}  pair score {pair:6.2f}  {text[:55]}...")
```

```text
cosine 0.634  pair score  -3.69  Anyone with a share link can view the file. Turn on Req...
cosine 0.630  pair score  -3.54  You can protect a share link with a password on the Tea...
cosine 0.629  pair score  -2.69  Send a link by email from the Share dialog; the people ...
cosine 0.578  pair score   4.05  What's new in 4.3: dark mode, faster thumbnails, a rede...
```

The cosine similarities (from the [embeddings guide](04-embeddings-and-similarity.md)) are
nearly flat, and the only passage that answers the question comes last. The second score puts
it first by a wide margin. The two scores come from two different kinds of model.

An embedding model is a **bi-encoder**: it turns the question and each passage into a vector
*separately*, and you compare the vectors. The passage's vector is made once, when the
documents are indexed, before anyone has asked anything. It has to stand for everything the
passage says. The release notes cover dark mode, thumbnails, settings, folder colours,
keyboard shortcuts and link tracking, so link tracking is one of six things that vector holds.
Pages that are only about links sit closer to a question about links.

A **cross-encoder** reads the question and one passage *together*, as one input, and outputs a
single number: how well this passage answers this question. Because both texts go through the
model at once, every word of the question can be checked against every word of the passage:
"who opened" against "see who opened". The model above, a small one called MiniLM, was trained
on MS MARCO, a large set of real search queries paired with passages people judged relevant.

The score is not a probability and not a cosine. For the question above it runs from about
-11 to +4 across the 20 candidates, and only the order within one question means anything; a
4.05 for one question and a 4.05 for another are not equally good matches. Cohere's
[reranking guide](https://docs.cohere.com/docs/reranking-best-practices) says the same of its
own scores, which it scales to between 0 and 1: they depend on the query.

An analogy. The bi-encoder is a librarian who wrote a one-line catalogue card for every book
years ago; you compare your question with the cards. The cross-encoder is a librarian who
takes your question and reads the relevant page of each book with it in mind. The second is
far better at spotting the answer and far too slow to do for the whole library. Where the
analogy breaks: the careful reader is still a small model and can be wrong, and it reads only
the books you hand it.

### Why not rerank everything

Speed decides the design. With embeddings, the passages are embedded once, ahead of time; each
question costs one embedding and some vector arithmetic, milliseconds even over millions of
passages once the vectors sit in a database built for the job. A cross-encoder has nothing to
prepare ahead of time. Every question needs one run of the model *per passage*, because the
passage must be read together with that question.

At a few milliseconds per short passage on an ordinary CPU, 20 candidates take well under a
tenth of a second. A million passages would take most of an hour, per question. The
[Sentence-BERT paper](https://arxiv.org/abs/1908.10084) gives the classic version: finding
the most similar pair among 10,000 sentences took about 65 hours by reading every pair
together, and about 5 seconds with embeddings.

So retrieval runs in two stages. A cheap first pass, keyword and embedding search fused as in
the [hybrid search guide](05-keyword-and-hybrid-search.md), fetches a generous pool. The
**reranker** reorders only that pool, and the top k of the new order goes into the prompt.

```mermaid
flowchart LR
    Q[Question] --> F["First pass: keyword + embedding<br/>milliseconds, whole collection"]
    F --> P["Pool: top 20 to 150"]
    P --> R["Reranker: reads each pair<br/>one model run per candidate"]
    R --> K["Top k = 5"] --> M[Prompt]
```

### Twenty candidates, before and after

Append this to rank all 46 articles by embedding, keep 20, and rerank them:

```python
names = list(docs)
doc_vecs = embed(list(docs.values()), "search_document: ")


def search(text, prefix="search_query: "):
    scores = doc_vecs @ embed([text], prefix)[0]
    return [names[i] for i in np.argsort(-scores)]


pool = search(question)[:20]
scores = list(reranker.rerank(question, [docs[n] for n in pool]))
reranked = [n for _, n in sorted(zip(scores, pool), reverse=True)]
for rank, (before, after) in enumerate(zip(pool, reranked), start=1):
    print(f"{rank:2}  {before:15} {after:15} (was {pool.index(after) + 1})")
```

```text
 1  share-link      release-4-3     (was 10)
 2  share-password  link-revoke     (was 5)
 3  link-email      link-copy       (was 7)
 4  link-guest      link-guest      (was 4)
 5  link-revoke     link-short      (was 6)
 6  link-short      link-list       (was 8)
 7  link-copy       link-email      (was 3)
 8  link-list       share-expiry    (was 9)
 9  share-expiry    link-preview    (was 12)
10  release-4-3     share-password  (was 2)
11  link-folder     share-link      (was 1)
12  link-preview    link-qr         (was 13)
13  link-qr         link-folder     (was 11)
14  limits          limits          (was 14)
15  upload-slow     plan-team       (was 17)
16  link-edit       offline         (was 19)
17  plan-team       link-edit       (was 16)
18  plan-students   upload-slow     (was 15)
19  offline         upload-resume   (was 20)
20  upload-resume   plan-students   (was 18)
```

The left column is the first pass, the right the reranked order. The release notes jump from
tenth to first, and `share-link`, which mentions links but says nothing about who opened one,
drops from first to eleventh. Below the top, the reranker shuffles pages that are all equally
useless, which is harmless: only the top five go anywhere.

At scale the gain is real but smaller than one hand-picked question suggests. In Anthropic's
[contextual retrieval](https://www.anthropic.com/news/contextual-retrieval) tests, reranking the
top 150 candidates down to 20 cut the share of relevant passages missing from the 20 from 2.9%
to 1.9%.

### The ceiling: a reranker only sees the pool

Suppose the pool had been 5 instead of 20. The release notes were tenth, so they never reach
the reranker, and no reranker, however good, can promote a passage it was never given.

That makes **recall at the pool size** (recall@20 here; the
[evals guide](08-evals-from-scratch.md#retrieval-metrics-worked-by-hand) works recall by hand)
the ceiling for everything after the first pass. Measure it first. If the right passage is
often missing from the pool, a reranker is the wrong fix; improve the first pass, the
chunking or the question. A larger pool raises the ceiling, and the reranking cost grows in
proportion to it.

A chat model can also rerank: you ask it to score or order the candidates. That is usually
more accurate and much slower and costlier than a small cross-encoder, with the same two-stage
shape and the same ceiling.

## When the question is the problem

### Rewriting a follow-up

In a chat, people ask follow-ups that lean on what came before. Search sees only the last
message. Append this, which asks the course's chat model to make the follow-up stand alone and
then searches with both versions:

```python
def ask(prompt):
    reply = ollama.chat(model="slop-qwen3-4b-instruct", options={"temperature": 0, "seed": 1},
                        messages=[{"role": "user", "content": prompt}])
    return reply.message.content.strip()


conversation = """user: How do I open a file when I have no connection?
assistant: Mark the file Available offline on your phone first."""
follow_up = "Does that work for whole folders too?"
rewritten = ask("Rewrite the last question so it can be understood without the conversation. "
                f"Reply with the question only.\n\nConversation:\n{conversation}\n\n"
                f"Last question: {follow_up}")
for q in [follow_up, rewritten]:
    results = search(q)
    print(f"{q}\n  'offline' is #{results.index('offline') + 1}; top 3: {results[:3]}")
```

```text
Does that work for whole folders too?
  'offline' is #30; top 3: ['upload-folder', 'link-folder', 'desktop-sync']
Can I mark entire folders as available offline too?
  'offline' is #1; top 3: ['offline', 'link-folder', 'upload-folder']
```

From 30th to first. The follow-up's only content word is "folders", so search returned folder
pages. The rewrite put "available offline" back.

**Query rewriting** means changing the question before it reaches search: making a follow-up
stand alone, fixing spelling, expanding abbreviations, or turning the user's words into the
documents' words. Ma and colleagues named the pattern
[Rewrite-Retrieve-Read](https://arxiv.org/abs/2305.14283) in 2023, observing that "there is
inevitably a gap between the input text and the needed knowledge in retrieval".

It is not free. The rewrite is a full model call, and it sits *before* the search, so the user
waits for it on every question it runs on. It can also go wrong silently: a rewrite that drops
"on Android" or changes "can't" to "can" searches for something else. Log the rewritten
question next to the original so you can see what was actually searched, and consider
rewriting only when there is a conversation to resolve.

### HyDE: search with a made-up answer

A question and its answer are different kinds of text. "Can I get my money back?" is short and
in the user's words; the answer is a statement in the help centre's words ("Refunds are given
within 14 days..."). **HyDE** (hypothetical document embeddings, from a
[2022 paper](https://arxiv.org/abs/2212.10496) by Gao, Ma, Lin and Callan) closes the gap from
the other side: ask a model to write a plausible answer, then search with *that*. A made-up
answer looks like an answer, so it lands near real answers. The authors are frank that the
generated document "is unreal and may contain false details"; the bet is that its shape and
vocabulary still point at the right neighbourhood, and the real passages found there supply
the facts.

Append this to try it on two questions:

```python
HYDE = ("Write a short paragraph, as it would appear in the help centre of a file-sharing app, "
        "that answers this question. Do not ask questions back.\n\nQuestion: ")
for q, right in [("Can I get my money back?", "billing-refund"),
                 ("What happens to my files if I stop paying?", "billing-cancel")]:
    guess = ask(HYDE + q)
    plain = search(q)
    hyde = search(guess, "search_document: ")  # the guess is a document, so embed it as one
    print(f"{q}\n  plain: '{right}' is #{plain.index(right) + 1}, top 2: {plain[:2]}")
    print(f"  HyDE:  '{right}' is #{hyde.index(right) + 1}, top 2: {hyde[:2]}")
    print(f"  guess: {guess}")
```

```text
Can I get my money back?
  plain: 'billing-refund' is #2, top 2: ['trash-empty', 'billing-refund']
  HyDE:  'billing-refund' is #1, top 2: ['billing-refund', 'account-delete']
  guess: Yes, you can get your money back under certain circumstances. If you've made a payment for a file-sharing service and later decide to cancel, you may be eligible for a refund. Refunds are typically processed within 5–7 business days, depending on the payment method and the specific service plan. [...]
What happens to my files if I stop paying?
  plain: 'billing-cancel' is #1, top 2: ['billing-cancel', 'account-delete']
  HyDE:  'billing-cancel' is #2, top 2: ['account-delete', 'billing-cancel']
  guess: If you stop paying for your subscription, your account will remain active for a grace period of 30 days, during which you can still access and download your files. After that period, your files will be permanently deleted from our servers, and you will no longer be able to access them. [...]
```

The guesses are shortened here (`[...]`), and their wording may differ when you run it.

The first question shows HyDE working. Plain search put `trash-empty` first: "get back" sits
near "recover emptied items". The guess says "refund", the help centre's word, and the refund
page moves to first.

The second shows it misleading. Plain search already had the right page first. The model knew
nothing about this app, so it guessed what many apps do: a 30-day grace period, then the files
are removed. That guess is about deletion, so it lands next to the account-deletion page, which
takes first place. The real answer is that you keep paid features until the end of the billing
period. HyDE helps when a model can guess the *language* of the answer; it misleads when the
answer is specific to your product (a policy, an error code, a feature name) and the guess
confidently describes something else.

Two rules follow. Never show the guess to the user: it is a search key, not an answer. And it
costs more than a rewrite: a paragraph is roughly ten times as many generated words as a
one-line question, and generated words are what you wait for.

### Multi-hop: when one search cannot be enough

"Which plan do I need to upload a 5 GB file?" The help centre answers it across two pages:

- `upload-limit`: "Files up to 2 GB upload on every plan. Larger files need the Large Files
  add-on."
- `plan-business`: "The Business plan adds ... the Large Files add-on at no extra cost."

Append this to search for the question, then for the follow-up you would write after reading
the first page:

```python
for q in ["Which plan do I need to upload a 5 GB file?",
          "Which plan includes the Large Files add-on?"]:
    print(q, search(q)[:5])
```

```text
Which plan do I need to upload a 5 GB file? ['upload-limit', 'plan-personal', 'storage-full', 'upload-folder', 'plan-business']
Which plan includes the Large Files add-on? ['plan-business', 'upload-limit', 'plan-team', 'plan-personal', 'limits']
```

The first search finds the first page and puts the Business page fifth, behind the Personal
plan page, which is a wrong lead. Fifth is as good as a miss: the page got there only because
the question says "plan" and there are just 46 articles. Nothing else in the question points at
it, and in a help centre with thousands of articles it would be far outside the top five.
Reranking does not help: it scores each passage against the question on its own, and the
Business page on its own says nothing about uploads or 5 GB. Reranking these 20 candidates
moves it from fifth to seventh, out of the prompt.

The words that connect the two pages, "Large Files add-on", are not in the question. They come
from the first page. Once you have read it, the second search finds the Business page first.

That is a **multi-hop** question: answering it takes several steps, and each search depends on
what an earlier one found. The authors of
[IRCoT](https://arxiv.org/abs/2212.10509) put it as "what to retrieve depends on what has
already been derived". So a multi-hop question needs a loop: search, read, decide the next
search, until the answer is complete.

```mermaid
flowchart LR
    Q["Which plan for a 5 GB file?"] --> S1["Search 1"] --> R1["upload-limit:<br/>needs the Large Files add-on"]
    R1 --> W["Model writes the next question"] --> S2["Search 2: which plan<br/>includes the add-on?"] --> R2["plan-business"]
    R2 --> A["Answer: Business"]
```

Other questions are several questions at once, and none of the parts depends on another's
answer. Those can be split up front. "How much more storage does the Team plan give than the
Personal plan?" becomes two independent searches, one per plan, that can run at the same time;
merge their results with reciprocal rank fusion, as in the hybrid search guide. In a large
collection that keeps one part from crowding the other out of the top results. Splitting a
question into several searches is called **query decomposition**, or **multi-query** when a
model writes several versions of the same question. Either way it costs a model call to split
the question and one search per part. The loop costs more: a model call per hop, one after
another, and it can stop too early or wander.

## Filters and routing: search less of the collection

### Metadata filters

Suppose the help centre had one page on offline files for Android and one for iPhone. They
would say nearly the same thing in nearly the same words, so their embeddings would be nearly
the same, and no amount of similarity could tell which one an Android user needs. But the app
knows the user's device.

**Metadata** is the extra fields you store with each passage: platform, product version,
plan, language, date, and who may see it. A **metadata filter** restricts the search to
passages whose fields match, such as `platform = android`. The value usually comes from what
the application already knows about the user, not from the question. When it must come from
the question ("in version 4, how do I..."), a model can extract it, which is one more model
call and one more thing that can be wrong.

*When* the filter is applied matters. Say the five most similar passages include one for
Android:

| Approach | What happens | Android results |
|---|---|---|
| Search, keep 5, then filter | four of the five are dropped | 1 |
| Filter, then compare with every match | exact, slower when many passages match | 5 |
| Filter during the search | the database skips non-matching passages as it searches | 5 |

Filtering after the cut is the classic bug: the user gets one result, or none, while good
Android passages sat at ranks 6 to 20. Vector databases such as Qdrant
[filter during the search](https://qdrant.tech/articles/vector-search-filtering/) for this
reason. Permissions are the filter that is never optional: a passage the user may not read
must be excluded by the search itself. Asking the model not to mention it is not a control.

### Routing

**Routing** picks *which* collection to search: billing questions to the billing pages, API
questions to the API reference. A router can be a few keyword rules (free), a comparison of
the question's embedding with a description of each collection (one embedding), or a chat
model asked to classify the question (one more model call). A wrong route is the pool problem
again: the answer is unreachable, and nothing downstream can recover it. Questions that span
two collections ("does the API respect the plan's upload limit?") defeat any single route, so a
router needs a fallback, such as searching several collections or all of them.

## Long context instead of retrieval

[RAG from first principles](03-what-rag-is.md#why-not-paste-in-everything) priced the
alternative of pasting everything into the prompt: money, time and attention on every call.
Sometimes it is still the better choice:

- **The material fits comfortably and is small.** One contract, one manual. Anthropic's
  guidance is that below about 200,000 tokens you can often skip retrieval.
- **The question needs all of it.** "List every deadline in this contract", "How many articles
  mention the admin console?" or "Summarize the changes since version 3" cannot be answered from
  the top five chunks, because no five chunks contain the whole answer.
- **Traffic is low.** Paying for 50,000 input tokens on each of twenty questions a day is cheap;
  on twenty thousand it is not.

Retrieval wins when the collection is bigger than the window, changes often, serves many
questions, or needs precise citations.

### What "lost in the middle" means

"Fits in the window" is not the same as "gets used". In the
[Lost in the Middle](https://arxiv.org/abs/2307.03172) experiments (Liu and colleagues, 2023), a
model got a question and 20 Wikipedia passages, about 4,000 tokens, exactly one of which held
the answer. The researchers moved that passage from first place to last. GPT-3.5-Turbo
answered about 76% correctly when it was first and about 54% when it was near the middle. With
no passages at all, from memory alone, it scored 56.1%. In the middle, the right passage plus
19 distractors did worse than no passages. Accuracy rose again towards the end, a U shape.

Two things are easy to miss. The context was only 4,000 tokens, so this is not a problem of
huge windows only. And handing over more did not help much: in a follow-up test with real search
results, 50 passages instead of 20 raised accuracy by only about 1.5 points.

Newer models are much better at finding a sentence pasted into a long document, the
"needle in a haystack" test. When the question and the needle share few words, the picture is
worse: in [NoLiMa](https://arxiv.org/abs/2502.05167) (2025), 11 of 13 models scored less than
half their short-input score once the input reached 32,000 tokens, and Chroma's
[Context Rot](https://www.trychroma.com/research/context-rot) report found the same decline
across 18 models even on simple tasks. In practice: put the strongest passages first (another
job a reranker does), keep k small, and measure answer quality at the context size you will
actually send.

## Semantic caching: reusing an answer

Many users ask the same things. An **exact cache** stores each answer under the question's
text, lightly normalized (lowercase, collapse spaces), and returns it when the same text comes
again. It rarely hits, because people word things differently.

A **semantic cache** stores the question's embedding with the answer. A new question is
embedded and compared with the cached ones; if the closest is above a similarity
**threshold**, its answer is returned. Search and generation are skipped entirely, so a hit
costs one embedding instead of a full answer.

The risk is a wrong hit. Append this to compare pairs of questions, some that should share an
answer and some that must not:

```python
pairs = [
    ("How do I delete my account?", "How can I close my account?", True),
    ("How do I delete my account?", "How do I delete my team?", False),
    ("How do I turn on two-factor sign-in?", "How do I turn off two-factor sign-in?", False),
    ("How do I turn on two-factor sign-in?", "Where do I enable 2FA?", True),
    ("Why was I signed out?", "Why do I keep getting logged out?", True),
    ("How do I share a file with a password?", "How do I share a file without a password?",
     False),
    ("How long are deleted files kept?", "How long are deleted accounts kept?", False),
    ("Can I upload files bigger than 2 GB?", "Is there a maximum file size for uploads?", True),
]
rows = []
for a, b, same in pairs:
    va, vb = embed([a, b], "search_query: ")
    rows.append((float(va @ vb), "same" if same else "DIFFERENT", f"{a} / {b}"))
for sim, verdict, text in sorted(rows, reverse=True):
    print(f"{sim:.3f}  {verdict:9}  {text}")
```

```text
0.941  DIFFERENT  How do I turn on two-factor sign-in? / How do I turn off two-factor sign-in?
0.935  DIFFERENT  How do I share a file with a password? / How do I share a file without a password?
0.914  DIFFERENT  How long are deleted files kept? / How long are deleted accounts kept?
0.862  same       Can I upload files bigger than 2 GB? / Is there a maximum file size for uploads?
0.857  same       How do I delete my account? / How can I close my account?
0.800  DIFFERENT  How do I delete my account? / How do I delete my team?
0.734  same       Why was I signed out? / Why do I keep getting logged out?
0.703  same       How do I turn on two-factor sign-in? / Where do I enable 2FA?
```

The three most similar pairs are the three that must not share an answer. "On" and "off" are
one word in a sentence that is otherwise identical, and an embedding records the topic far more
than that one word. No threshold separates the two groups here: to reuse the answer for "Where
do I enable 2FA?" (0.703), you must accept anything above 0.70, and then "turn off" gets the
answer for "turn on".

A wrong hit is worse than a miss. A miss costs one model call. A wrong hit serves a confident,
wrong answer with no model in the loop to notice. Three precautions:

- **Pick the threshold from your own pairs**, including near-misses like these, and count false
  hits, not only hits. The [vCache paper](https://arxiv.org/abs/2502.03771) (2025) argues that
  one threshold for every question cannot give a predictable error rate.
- **Key the cache on everything that changes the answer**: the user's plan, their permissions,
  the documents' version. "What is my storage limit?" has a different answer for each plan.
- **Empty it when the documents change**, or it keeps serving the old answer.

Start with an exact cache. Add a semantic one only if your traffic repeats enough to matter and
your measurements show the false-hit rate is acceptable.

## Every technique has a price

| Technique | Fixes | Extra cost per question | Main risk |
|---|---|---|---|
| Reranker | right passage in the pool but ranked low | one cross-encoder run per candidate, after search | cannot see past the pool |
| Rewrite | follow-ups, user wording | one model call, a short reply, before search | drops or changes a condition |
| HyDE | question and answer use different words | one model call, a paragraph, before search | an invented guess pulls the wrong page |
| Decomposition | questions that are several questions | one model call plus a search per part | more candidates, more noise |
| Multi-hop loop | a fact that leads to another fact | a model call and a search per hop, one after another | stops early or wanders |
| Filter | wrong platform, version or permission | almost none | a wrong value hides the answer |
| Router | wrong collection | none to one model call | a wrong route hides the answer |
| Long context | questions that need the whole document | many more input tokens on every call | lost in the middle |
| Semantic cache | the same question asked again | one embedding; saves a whole answer on a hit | a confident wrong answer |

How to choose, with the [evals guide](08-evals-from-scratch.md)'s tools:

1. Measure the baseline: recall@k and MRR on your test questions, plus latency and model calls
   per question.
2. Read the misses. A passage ranked 6 to 20 calls for a reranker; one ranked 30th after a
   follow-up calls for a rewrite; one that no single search finds calls for hops; one from the
   wrong product calls for a filter.
3. Add one technique, run the same questions again, and keep it only if the gain beats its
   cost. Look at the kinds of question separately: HyDE can lift vague questions and sink ones
   about error codes, and the average hides both.

Stacking is not free either. Each step feeds the next, so a rewrite that drops "Android" makes
the filter, the reranker and the answer all work on the wrong question. Many systems run the
cheap steps always (filters, a reranker over a small pool) and the expensive ones only when
needed: rewrite when there is a conversation, search again when the first results score low.

## Common misconceptions

- **"A reranker fixes retrieval."** It reorders what the first pass fetched. A passage outside
  the pool stays invisible, so recall at the pool size is its ceiling. Measure that first.
- **"More techniques stacked means better answers."** Each adds latency and its own failure,
  and each feeds its mistakes to the next step. Keep only what a measurement says earns its
  place.
- **"A big context window makes RAG unnecessary."** It helps when the material is small and the
  question needs all of it. Otherwise you pay for every token on every call, and models use the
  middle of long inputs less reliably, even at a few thousand tokens.
- **"Query rewriting is free."** It is a model call before the search can start, paid on every
  question it runs on, and a bad rewrite quietly searches for a different question.
- **"A HyDE guess is a draft answer."** It is a search key that may contain invented facts. It
  never goes to the user.

## Check yourself

1. Embedding search returns the right passage at rank 35. The pool is 30, the reranker keeps 5.
   What does the reranker do for this question, and what would you change?

   <details><summary>Answer</summary>

   Nothing: the passage never reaches it. Either raise the pool past 35 (the reranking cost
   grows with it) or improve the first pass: add keyword search, change the chunking, rewrite
   the question. Check recall@30 over all your questions before deciding.

   </details>

2. Why is a cross-encoder more accurate than comparing two embeddings, and why can't it replace
   them?

   <details><summary>Answer</summary>

   It reads the question and the passage together, so it can check the question's words against
   the passage's words, while a passage's embedding was made before the question existed and has
   to stand for everything in the passage. It cannot replace embedding search because it needs
   one model run per passage for every question, nothing precomputed: fine for 20 candidates,
   impossible for a million.

   </details>

3. Your chatbot answers the first question well and the follow-ups badly. What do you check
   first, and what is the usual fix?

   <details><summary>Answer</summary>

   Check what was searched for a follow-up: probably the bare follow-up ("what about folders?"),
   which lacks the topic. The fix is to rewrite the follow-up into a standalone question using
   the conversation, and to log the rewrite so you can check it.

   </details>

4. HyDE improves vague "how do I" questions on your test set but makes questions about error
   codes worse. Why might that be?

   <details><summary>Answer</summary>

   The model can guess the language of a how-to answer, but it does not know what your error
   codes mean, so its guess describes some other problem and pulls the search towards that
   page. Run HyDE only where it helps, or keep the original question in the search alongside the
   guess, and measure each kind of question separately.

   </details>

5. "Which plan includes the feature that lifts the 2 GB limit?" fails even with a reranker.
   Why, and what works?

   <details><summary>Answer</summary>

   It is multi-hop: the plan page never mentions the 2 GB limit, so it matches the question
   poorly, and a reranker judges each passage against the question alone. Search for the
   feature first, read its name, then search for which plan includes that feature.

   </details>

6. You filter search results by `platform = android` and users often get one result or none.
   What is the likely bug?

   <details><summary>Answer</summary>

   The filter runs after the top k was cut, so the Android passages ranked below k were never
   considered. Filter before or during the search.

   </details>

7. A semantic cache with threshold 0.90 returns the answer to "How do I turn on two-factor
   sign-in?" for "How do I turn off two-factor sign-in?". Raise the threshold to 0.95?

   <details><summary>Answer</summary>

   It would stop this hit (0.941 in this guide), but such pairs can score higher still, and a
   higher threshold also loses most real paraphrases, which often score 0.70 to 0.86. Choose the
   threshold by counting hits and false hits on your own pairs, including near-misses, and
   consider whether a semantic cache is worth its risk for these questions at all.

   </details>

## Go deeper

- [Retrieve & Re-Rank](https://sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html),
  Sentence Transformers documentation. The two-stage design explained by the library that
  popularized it, with code; the best next step for a working engineer.
- [Sentence-BERT](https://arxiv.org/abs/1908.10084), Reimers and Gurevych, 2019. The paper
  behind the bi-encoder and cross-encoder split and the 65 hours against 5 seconds figure.
- [Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval),
  Anthropic, 2024. Embeddings, BM25 and a reranker measured step by step on real data.
- [Precise Zero-Shot Dense Retrieval without Relevance Labels](https://arxiv.org/abs/2212.10496),
  Gao and colleagues, 2022. The HyDE paper; the first two pages give the idea and why the
  false details matter less than you would think.
- [Interleaving Retrieval with Chain-of-Thought Reasoning](https://arxiv.org/abs/2212.10509),
  Trivedi and colleagues, 2023. Why one search fails multi-hop questions and how a search,
  reason, search loop fixes it.
- [Lost in the Middle](https://arxiv.org/abs/2307.03172), Liu and colleagues, 2023. The
  position experiments; Figure 1 alone tells the story.
- [Context Rot](https://www.trychroma.com/research/context-rot), Chroma, 2025. A readable
  report on how 18 recent models degrade as input grows, and why needle tests flatter them.
- [Filtering in vector search](https://qdrant.tech/articles/vector-search-filtering/), Qdrant.
  Pre-, post- and in-search filtering with a worked example; for anyone wiring filters into a
  vector database.
- [vCache: Verified Semantic Prompt Caching](https://arxiv.org/abs/2502.03771), Schroeder and
  colleagues, 2025. Why one similarity threshold gives unpredictable wrong hits, and an
  alternative; for when you build a cache for real.

## Try it here

- `./slop search` shows the first-pass list for any question
  ([reference](../cli.md#slop-search)). Try a follow-up phrased as you would in a chat and see
  where the page you meant lands.
- [Lab 02](../labs/02-cross-encoder-reranker.md) adds a cross-encoder reranker and measures it.
  [Lab 23](../labs/23-query-rewriting-hyde-multi-query.md) tries rewriting, HyDE and
  multi-query on multi-hop questions. [Lab 24](../labs/24-metadata-filters-and-source-routing.md)
  builds filters and routers, [lab 25](../labs/25-long-context-versus-rag.md) compares long
  context with RAG, and [lab 27](../labs/27-semantic-caching.md) measures a semantic cache's
  hits and false hits.
- [Context engineering](../field-guide/context-engineering.md) in the field guide covers what
  fits in the course's context window and how passages are ordered in the prompt.
