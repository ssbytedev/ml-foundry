# One-Day Prep: Capital One Research Chats (NeurIPS Track)

**You:** Lead SWE, marketing, ads & offer experimentation
**Goal:** Land a concrete role on a paper headed for NeurIPS 2027 (main track or workshop)
**Calls:** Sambit Sahu (top priority), Nam Nguyen, Anoop Kumar, Igor Melnyk

---

## 0. The 1-day plan (about 8 hours)

| Time | Block | Output |
|---|---|---|
| Hour 1 | Section 2: Crash course (concepts) | You can explain each concept in 2 sentences |
| Hours 2–3 | Sambit's papers (T1, Default MoE) | 3-line summary of each and your idea |
| Hour 4 | Nam's papers (TTM, TimeSqueeze) | Same |
| Hour 5 | Anoop's papers (Uncertainty, Con-RAG) | Same |
| Hour 6 | Igor's papers (AOT, BRIDGE) | Same |
| Hour 7 | Section 4: Answer key, said **out loud** | Pitch under 30 sec, answers under 60 sec |
| Hour 8 | Prepare 2–3 numbers from your own work (scale, lift, speedup) and your asks | Notes you can glance at during the call |

**How to read a paper in 30 minutes:** abstract → Figure 1 → intro's last paragraph (contributions) → main results table → conclusion/limitations. Skip proofs.

---

## 1. Your positioning

### 30-second pitch
> "I'm a Lead SWE running large-scale marketing, ads and offer experiments, so rigorous evaluation and experiment infrastructure is my day job. I want to bring that to research: make your experiments faster and more trustworthy, and own the engineering side of a paper end to end. I'm aiming to contribute to a NeurIPS submission this cycle."

### Map your work to theirs
| What you do | What it's called in ML research | Who cares most |
|---|---|---|
| A/B tests, significance, guardrail metrics | Evaluation rigor: seeds, confidence intervals, ablations, benchmarks | Everyone, especially Sambit and Anoop |
| Bandits / adaptive allocation | RL and policy optimization (rewards, GRPO) | Anoop, Igor |
| Offer accept / decline data | Preference data (chosen vs rejected, often unpaired) | Igor |
| Customer event streams, campaign response over time | Sequence and time series modeling | Nam, Igor (BRIDGE) |
| Experiment platforms, pipelines at scale | Training/eval infrastructure, reproducibility | Sambit |
| Uplift / incrementality | Causal inference | Good general bonus |

### What you're asking for (be explicit)
1. A specific piece to own (benchmark, eval harness, data pipeline, ablation infrastructure, or a domain experiment)
2. A target venue and timeline (NeurIPS 2027 main or a workshop)
3. A time arrangement (20% time, side project or internal move), with your manager aligned

---

## 2. Crash course: what to learn fast

Learn each to the level of "I can explain it to a smart colleague in two sentences."

### Core LLM basics
- **Transformer / attention:** each token looks at the other tokens to build its representation. Cost grows with the square of the sequence length.
- **Pre-training vs fine-tuning:** learning general patterns from huge data, then adapting to a task.
- **Inference cost:** tokens × model size. Long contexts are expensive.

### Mixture-of-Experts (MoE) → Sambit
- An MoE layer has many "expert" sub-networks. A **router** sends each token to only the top-K experts, so you get a big model at the compute cost of a small one.
- **The problem:** experts that weren't picked give the router no learning signal (the update is "sparse"), which causes instability and poor load balance.
- Vocabulary: *Top-K routing, load balancing, sparse vs dense gradient*.

### LLM agents and tool use → Sambit
- An agent is an LLM that plans, calls tools/APIs, reads the results and continues across turns.
- Hard parts: **dependencies between tool calls**, remembering earlier results, and deciding whether to reuse or recompute.
- Benchmarks score whether the agent made the right calls in the right order and finished the task.

### Time series foundation models → Nam
- Pre-train one model on many time series datasets, then forecast new series **zero-shot** (no training) or **few-shot**.
- **Patching:** group consecutive time steps into one token, which shortens the sequence and saves compute but can blur fine detail.
- **Channels / exogenous variables:** several related series; outside drivers (e.g., promotions) that affect the target.

### Preference alignment → Igor (and Anoop)
- **RLHF:** learn a reward model from human preferences, then optimize the LLM against it.
- **DPO:** skips the reward model and trains directly on (prompt, chosen, rejected) pairs.
- **Paired vs unpaired preferences:** paired means good and bad answers to the same prompt; unpaired means just piles of good and bad examples.
- **Reward model:** a model that scores how good an output is.

### RL for LLMs → Anoop
- **GRPO (Group Relative Policy Optimization):** generate several answers per prompt and reward each relative to the group average, with no separate critic model.

### Uncertainty quantification → Anoop
- **Epistemic uncertainty:** the model doesn't know (fixable with more knowledge or capability).
- **Aleatoric uncertainty:** the question itself is ambiguous (not fixable).
- Used to **detect hallucinations** and let the model **abstain** when unsure.
- **RAG (retrieval-augmented generation):** fetch relevant documents, then have the LLM answer using them.

### Graphs + sequences → Igor and Nam (BRIDGE)
- **GNN (graph neural network):** learns from nodes and their connections.
- Customer data is both: each customer has an event sequence, and customers are linked (transactions, referrals).

### How NeurIPS works (have this cold)
- **Main track:** around a 25% acceptance rate, full papers, double-blind review on OpenReview. The deadline is usually **mid-May** (check neurips.cc for 2027 dates).
- **Workshops:** shorter papers, deadlines usually **late summer**, easier to get into, still presented at NeurIPS.
- A strong paper needs a **clear contribution**, **strong baselines**, **ablations**, and **reproducibility**. Engineers make or break the last three.
- At Capital One, expect an **internal publication review** before submission.

---

## 3. Paper briefs, one section per person

### Sambit Sahu: VP, LLM Core & Agentic AI (AI Foundations)
**Why he matters:** his group produced Capital One's main-track NeurIPS 2025 papers. He's your best route to a main-track paper. He also said yes to all possibilities.

**Paper 1: T1, a tool-oriented conversational dataset for multi-turn agentic planning** (NeurIPS 2025, main)
- arXiv: https://arxiv.org/abs/2505.16986
- NeurIPS page: https://neurips.cc/virtual/2025/poster/121458
- **In 3 lines:** a dataset and benchmark of multi-turn conversations where an agent must plan tool calls that depend on each other. It spans 9 travel domains (flights, hotels, restaurants and combinations) and includes a cache for short- and long-term memory, so the agent must decide whether to **reuse or recompute** results. It also introduces T1-Agent and benchmarks open models.
- **Where you fit:** a T1-style benchmark for a financial or offer domain (eligibility checks → pricing → compliance → messaging: real tool dependencies), or owning the evaluation harness.

**Paper 2: Dense Backpropagation Improves Training for Sparse Mixture-of-Experts** (NeurIPS 2025, main)
- arXiv: https://arxiv.org/abs/2504.12463
- NeurIPS proceedings: https://papers.nips.cc/paper_files/paper/2025/hash/f69707de866eb0805683d3521756b73f-Abstract-Conference.html
- **In 3 lines:** MoE routers learn only from the experts they picked. "Default MoE" fills in the missing experts with a **running average (EMA) of each expert's past outputs**, so the router gets a signal from every expert while compute stays sparse. It beats standard Top-K routing at little extra cost.
- **Where you fit:** ablation and benchmarking infrastructure, training throughput, inference-cost measurement. Their postings ask for compression and parallelism experience.

**Questions to ask Sambit**
- "What's the next T1-style benchmark or agent project, and where is evaluation the bottleneck?"
- "Would a finance-domain agent benchmark be interesting as a NeurIPS Datasets & Benchmarks submission?"
- "What piece could I own end to end?"

---

### Nam Nguyen: Senior Distinguished Applied Researcher
**Why he matters:** time series foundation models. Your campaign and offer data is time series, so this is the most natural fit for your domain.

**Paper 1: Tiny Time Mixers (TTMs)** (NeurIPS 2024, main; co-authored with IBM Research)
- arXiv: https://arxiv.org/abs/2401.03955
- **In 3 lines:** a **tiny** pre-trained forecasting model (from about 1M parameters) trained only on public data. It beats much larger models at zero/few-shot forecasting, uses adaptive patching and resolution tricks, adds exogenous signals during fine-tuning, and runs on a CPU.

**Paper 2: TimeSqueeze: dynamic patching for efficient time series forecasting** (NeurIPS 2025 workshop on time series foundation models)
- arXiv: https://arxiv.org/abs/2603.11352
- NeurIPS page: https://neurips.cc/virtual/2025/130454
- **In 3 lines:** a fixed patch size either wastes compute (patches too small) or blurs detail (too big). TimeSqueeze uses a light encoder first, then **variable-size patches**: small where the signal is busy, large where it's flat. The result is a cheaper long context without losing accuracy.

**Where you fit:** marketing data is **bursty** (campaign launches, holidays, offer drops), which is exactly the case dynamic patching is built for. Pitch testing these models on campaign response, redemption or engagement series, with promotions as exogenous variables.

**Questions to ask Nam**
- "Have you tested TTM or TimeSqueeze on bursty, promotion-driven series? Marketing data could be a strong real-world test."
- "What's the plan for the next submission, and where would engineering or data help most?"

---

### Anoop Kumar: Sr. Distinguished Applied Researcher / Sr. Director
**Why he matters:** LLM reliability, meaning uncertainty and consistency. His group also has the Con-RAG paper listed at **NeurIPS 2026** (link below), so they're actively shipping papers.

**Paper 1: Uncertainty as Feature Gaps** (NeurIPS 2025 workshop; also ICLR 2026)
- arXiv: https://arxiv.org/abs/2510.02671
- NeurIPS page: https://neurips.cc/virtual/2025/125191
- **In 3 lines:** a method that measures how unsure an LLM is when answering from a given context (as in RAG). It defines the model's uncertainty as the **gap between its internal features and an ideal model's**, approximated by three features: relying on the context, understanding the context, and honesty. It beats existing unsupervised methods with almost no inference overhead.

**Paper 2: Improving Consistency in RAG with Group Similarity Rewards (Con-RAG)** (NeurIPS 2025 workshop; listed at NeurIPS 2026)
- arXiv: https://arxiv.org/abs/2510.04392
- NeurIPS 2026 page: https://neurips.cc/virtual/2026/poster/150565
- **In 3 lines:** RAG answers change when the same question is reworded. The paper breaks consistency into retriever, generator and end-to-end parts, then trains with **PS-GRPO**: generate answers for paraphrases and reward each by how similar it is to the others. It also adds a cheaper approximation for scale.

**Where you fit:** consistency and uncertainty matter for customer-facing LLM output (offer explanations, marketing copy, agent replies). You know how to measure "same input, same outcome" rigorously, which is A/A testing thinking.

**Questions to ask Anoop**
- "What's the next step after Con-RAG, and which evaluation pieces are still manual?"
- "Would consistency or uncertainty for customer-facing offer messaging be a good testbed?"

---

### Igor Melnyk: Distinguished Applied Researcher
**Why he matters:** preference alignment and customer sequence modeling. Offer accept/decline data is preference data.

**Paper 1: Distributional Preference Alignment of LLMs via Optimal Transport (AOT)** (NeurIPS 2024, main; first author, with IBM Research co-authors)
- arXiv: https://arxiv.org/abs/2406.05882
- NeurIPS page: https://neurips.cc/virtual/2024/poster/96822
- **In 3 lines:** instead of comparing one good and one bad answer at a time, AOT makes the **whole distribution** of rewards for good answers beat the distribution for bad ones (first-order stochastic dominance). This becomes a 1-D optimal transport problem solved by **sorting**. It works on **unpaired** preference data and reached the top of the 7B class.
- **Key point for you:** AOT works with **unpaired** data, and offer outcomes are naturally unpaired (a customer accepts one offer, someone else declines another).

**Paper 2: BRIDGE, end-to-end sequence–graph learning** (NeurIPS 2025 workshop)
- arXiv: https://arxiv.org/abs/2510.25126
- NeurIPS page: https://neurips.cc/virtual/2025/127609
- **In 3 lines:** real data is both sequences (each customer's events) and graphs (links between customers). BRIDGE trains a sequence encoder and a GNN **jointly**, with token-level cross-attention between neighbors' events. It beats graph-only, temporal-graph and sequence-only models on relationship prediction and fraud detection.

**Where you fit:** offer and response histories as sequences, households or referrals as graphs, and accept/decline as unpaired preferences.

**Questions to ask Igor**
- "Is there appetite to test AOT-style distributional alignment on real unpaired decision data, like offer outcomes?"
- "Where's BRIDGE going next, and could marketing engagement be another application?"

---

## 4. Answer key

### A. Questions they'll likely ask you (model answers; fill in brackets)

**Q1. Why do you want to do research / publish at NeurIPS?**
> "I've spent [X years] building experimentation systems where the hard part is knowing whether a result is real. Research is the same problem at a deeper level. I want to work on problems that generalize beyond one product, and publishing forces a level of rigor I enjoy."

**Q2. You're a software engineer, not a researcher. What can you actually contribute?**
> "Three things. First, evaluation rigor: I design experiments with proper baselines, variance and significance every day. Second, infrastructure: I can make experiments run faster and reproducibly at scale. Third, domain data: I know Capital One's marketing and offer data and where it's interesting for research. I'm not pitching myself as the person who invents the method; I'm pitching myself as the person who makes the paper solid and ships it."

**Q3. Tell me about a hard experiment you ran.**
> Structure: **problem → why it was hard (bias, interference, low power, novelty effects) → what you did → result with a number → what you learned.** Use [your best example]. End with how that skill transfers to evaluating models.

**Q4. How much time can you commit? Does your manager know?**
> "I'm thinking [20% time / X hours a week] to start, and open to a bigger move if it fits. I've [talked / will talk] to my manager and want to set it up properly." (Talk to your manager **before** the calls if you can.)

**Q5. What would you want to work on?**
> Give **one** idea tailored to that person (Section 3), then: "But I'd rather plug into what you're already planning for 2027. Where's the bottleneck?"

**Q6. How comfortable are you with PyTorch / ML tooling?**
> Be honest: "[My level]. I ramp fast, and I'd plan to [reproduce one of your results in the first 2 weeks] to get up to speed."

**Q7. What do you know about our work?**
> Give the 3-line summary from Section 3 for one paper, plus one sharp question about it.

### B. Concept quick-check (test yourself; answers below each)

1. **Why do MoE models train unstably?**
   The router only gets a learning signal from the experts it picked, so the update is sparse and noisy.
2. **What does Default MoE do?**
   It fills in outputs for unpicked experts with a running average of their past outputs, so the router gets a dense signal while compute stays sparse.
3. **What makes T1 harder than single-turn tool benchmarks?**
   Tool calls depend on each other across many turns, and the agent must remember results and decide to reuse or recompute them.
4. **What is zero-shot forecasting?**
   Forecasting a new series with a pre-trained model and no training on that series.
5. **What's the trade-off in patching, and how does TimeSqueeze address it?**
   Small patches are accurate but expensive; big ones are cheap but blur detail. TimeSqueeze sizes patches to how busy the signal is.
6. **Why does TTM matter?**
   It shows tiny models (about 1M parameters) can beat huge ones at zero/few-shot forecasting and run on a CPU.
7. **DPO vs RLHF?**
   RLHF trains a reward model and then optimizes against it; DPO trains directly on chosen/rejected pairs with no separate reward model.
8. **What's special about AOT?**
   It aligns whole reward distributions (good beats bad at every quantile) and works on unpaired data.
9. **Epistemic vs aleatoric uncertainty?**
   Epistemic: the model doesn't know (fixable). Aleatoric: the question itself is ambiguous (not fixable).
10. **What is GRPO?**
    RL that samples several answers per prompt and rewards each relative to the group, with no critic model.
11. **What does Con-RAG optimize?**
    Consistency: answers to reworded versions of the same question should carry the same information.
12. **What problem does BRIDGE solve?**
    Most models use either the event sequences or the graph; BRIDGE learns both jointly and end to end.

---

## 5. During and after the call

**In the call (30 min):** 2 min rapport → 30-sec pitch → let them talk about plans (most of the time) → your one idea → agree on **one concrete next step**.

**Close with:**
> "What would be a good first task for me to show value in the next 2–3 weeks?"

**Follow-up within 24 hours (Slack):**
> "Thanks for the time today, [Name]! As discussed, I'll [next step] by [date]. Excited about [specific thing they said]."

**Before committing:** confirm your manager is aligned, the time arrangement, your role and authorship expectations, and the internal publication review process.

---

## Links in one place
- T1 (Sambit): https://arxiv.org/abs/2505.16986
- Default MoE (Sambit): https://arxiv.org/abs/2504.12463
- Tiny Time Mixers (Nam): https://arxiv.org/abs/2401.03955
- TimeSqueeze (Nam): https://arxiv.org/abs/2603.11352
- Uncertainty as Feature Gaps (Anoop): https://arxiv.org/abs/2510.02671
- Con-RAG / Group Similarity Rewards (Anoop): https://arxiv.org/abs/2510.04392
- AOT (Igor): https://arxiv.org/abs/2406.05882
- BRIDGE (Igor): https://arxiv.org/abs/2510.25126
- Capital One at NeurIPS 2025: https://capitalone.science/blog/neurips-2025/
- NeurIPS dates: https://neurips.cc
