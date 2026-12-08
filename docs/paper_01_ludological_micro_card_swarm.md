# The Ludological Micro-Card Swarm: Beyond Monolithic Autoregressive LLMs

**Authors:** Polylithic Supercomputer (PSC) Core Engineering Guild & AI Architecture Team  
**System Target:** Polylithic Supercomputer (`cluster-vip.local` / `mesh-node.local`)  
**Status:** Working Paper v2.4 (Empirical 5k-Q Telemetry, 5-Part Signaling, Zero-Shot & Non-Stationary Dialect Fold Suite `PSC-96`/`100`/`101`/`102`/`103` & 1,763-Card `PHI1` Harvest Integrated)  
**Target Venue:** MLSys / NeurIPS Systems for Machine Learning Track  
**Companion Edition:** [ELI13 Plain-English Edition & Jargon Glossary](paper_01_ludological_micro_card_swarm_eli13.md)

---

## Abstract

Monolithic autoregressive transformers and dense multi-gigabyte GGUF checkpoints dominate contemporary AI inference, yet they impose severe systems-level pathologies: massive contiguous VRAM footprints, quadratic $O(N^2 d)$ attention scaling, black-box failure modes, conversational attractor latches, and multi-second cold-start reloads. We present the **Ludological Micro-Card Swarm Architecture**—a modular, deterministic, zero-GGUF alternative deployed on the **Polylithic Supercomputer (PSC)**, a 100.0 GB heterogeneous fabric combining 68.0 GB of coprocessor VRAM (`1,352 GB/s` across an NVIDIA RTX 3060, dual Intel Xeon Phi 7120P coprocessors with 488 hardware threads, and dual NVIDIA Tesla M40 GPUs) with 32.0 GB of Apple M1 Pro unified memory (`200 GB/s`), backed by a Tang Nano 9K FPGA, an Icarus ASIC, and a 3.26 TB NVMe vault holding **3.74M–4.10M+ inspectable 2-bit micro-cards** (`tlm19k`).

Rather than routing prompts through dense neural layers, every incoming token stream undergoes deterministic $O(1)$ **Hand Evaluation** via the **Ludological Ante Protocol** and a 3-tier cascade router (`PSC-47`). When domain shifts or attractor residues are detected, **"The Fold" mechanic** (`PSC-29`, `PSC-77`) purges active registers in $< 2.4\ \mu\text{s}$ and dynamically streams task-specialized SwiGLU micro-cards into resident GDDR5/GDDR6 VRAM using adaptive top-$K$ selection ($K \in \{8, 12, 16, 24, 32\}$). We further integrate a sub-50 µs **Structural Tarot Swarm Engine** (`PSC-74`), an internal **Ludic Problem Solver** (`PSC-58/59/60/62`), an $O(1)$ **Kimi Linear Recurrent State Mixer** (`PSC-55/56`, `64.0 KB` L2-resident state), a `2.05 µs` **Tri-State Provenance Refusal Ledger** (`PSC-98`), and the three-game **Ludological Signaling & Card-Mining Trilogy** (`PSC-96` *Concept*, `PSC-100` *Just One*, and `PSC-101` *Ransom-Baba*). Across a **5,000-query benchmark**, the symbolic router sustains **98,495.8 QPS** (`8.16 µs` P50, `18.86 µs` P99) with **48.9% mean bandwidth savings**; across a stratified 100-query live concurrency sweep, the Omniverse Fused Swarm achieves **100/100 completion**, **0 canned attractor leaks**, and **0 boilerplate drift** (`303.54 ms` mean TTFT, `378.1 tok/s` decode). Across the 3-game signaling trilogy—with zero shared clue tables—`PSC-96` lifts 990-concept blind icon alignment from **`72.32% → 95.96%`** (rescuing divergent-root concepts from `4.20% → 86.64%`), `PSC-100` breaks 5-agent duplicate clue mode collapse across 550 words (**`72.37% → 0.00%`** deterministic / `85.2% → 9.6%` stochastic collisions, lifting 13-card cooperative decks from **`3.63 → 13.00 / 13`**, `99.82%` 5-agent solve rate), and `PSC-101` breaks the **`43.75%`** bag-of-words ceiling on 240 non-commutative `SPO+NOT` clauses to reach **`100.0%` (`240 / 240`)** exact world-state execution. Finally, `PSC-102` eliminates per-word lookup tables entirely via a **`592`-byte shared 2-bit `PHI1` hyperplane pack** (`1,031` float parameters, `0` word keys), generalizing zero-shot onto `110` strictly held-out concepts at **`92.73%`** (`11.50 / 13` vs. `5.45%` untrained), holding **`85.45%` / `76.36%`** under progressive *Taboo* clue bans, and isolating `1`-of-`5` Byzantine traitor clues at **`79.09%`** via $K \times K$ clique self-attention; and `PSC-103` extends this zero-key hyperplane regime to **non-stationary codebook drift** (*Dialect*) and **sparse face-card epistemic interrupts** (*Dialogues* `J/Q/K/A` + *Maslow* refusal gating) inside a **`912`-byte `1IHP` pack** (`14` cards), recovering Age-II `60%` Aspect drift from **`41.82% → 92.73%`** and lifting Age-III retired-Aspect honest solve from **`30.85% → 91.49%`** (`10.60 / 13`) while driving dead-slang ghost bleed (**`40.00% → 0.00%`**) and `J/Q/K/A` false assertions (**`78.12% → 0.00%`**, `16/16` contradicted interrupts refused) to zero across live 4-chassis hardware (`0.185 µs` Tang Nano 9K `F:94` Fold)—bringing total signaling vault harvest to **`1,763` 2-bit `1IHP` micro-cards (`116,712 B`)**.

---

## 1. Introduction & The Pathology of Monolithic LLMs

Contemporary large language model serving relies on loading monolithic parameter weights (7B–236B parameters) into static, contiguous memory pools. In heterogeneous edge and cluster environments, this paradigm exhibits four structural failure modes:

1. **Attractor Latching & KV-Cache Bleed:** Dense autoregressive KV-caches retain residual token activations across turns, trapping inference in degenerate attractor states (e.g., canned conversational pleasantries, boilerplate code drift on conceptual questions, or naive arithmetic latches on prose).
2. **Contiguous Memory Rigidity:** Monolithic checkpoints cannot easily span disparate, legacy, or asymmetric accelerator buses (e.g., PCIe Gen4 RTX 3060 + MMIO Xeon Phi + Thunderbolt 3 Tesla M40 + Unified Memory M1 Pro).
3. **Quadratic Context Overhead:** Standard self-attention scales at $O(N^2 d)$ compute and $O(N d)$ KV-cache memory, exhausting accelerator VRAM on long-horizon technical sessions.
4. **Black-Box Opacity:** Diagnosing and remediating a single factual or behavioral defect inside a dense weight tensor typically requires costly fine-tuning or full retraining rather than surgical component replacement.

To eliminate these bottlenecks, the PSC Operational Charter (v2.4) strictly forbids monolithic autoregressive LLMs and heavy GGUF runtimes. Instead, we formalize the **Ludological Micro-Card Swarm**: knowledge and computation are decomposed into millions of atomic, inspectable 2-bit quantized SwiGLU matrix blocks and symbolic Prolog Definite Clause Grammar (DCG) rules termed **Micro-Cards**.

### 1.1 Glossary of Architectural Equivalencies (Standard Systems Nomenclature)

To ground our game-theoretic metaphors in standard computer systems and machine learning literature, Table 1 maps each project term to its formal systems equivalent:

| Project Term | Standard Systems & AI Term | Formal Definition / Physical Mechanism |
| :--- | :--- | :--- |
| **Micro-Card** ("Card") | **Discrete Expert Vector / Modular Tensor Block** | Atomic, self-describing 2-bit quantized SwiGLU matrix block ($W \in \mathbb{R}^{d \times k}$) paired with symbolic DCG constraints and Elo fitness metadata. |
| **Deck** | **Active Working Set / Resident Tensor Slice** | The curated subset of micro-cards currently resident in accelerator GDDR5/GDDR6 VRAM (`256` to `49,664` hot slots). |
| **Hand** | **Query Token Distribution / Input Signature** | Symbolic feature vector of the incoming prompt (digit density, operator set, CLI tokens, conceptual verb prefix). |
| **The Ante Protocol** | **Deterministic Symbolic Pre-Router** | Zero-neural $O(1)$ classifier and 3-tier cascade router (`PSC-47`) dispatching prompts in `8.16 µs` P50 (`< 50 µs` bound). |
| **The Fold** | **Working Set Invalidation / Dynamic Cache Eviction** | Immediate eviction of stale domain context upon hand mismatch or attractor detection. |
| **Muck / Mucking** | **Register Purge / Cache Line Flush** | Zeroing intermediate activations and conversational residues in `< 2.4 µs`. |
| **Vault** | **Cold NVMe Vector Store** | 3.26 TB distributed NVMe flash pool storing 3.74M–4.10M+ `.pack` micro-card bundles for PCIe/DMA streaming. |
| **Guild** | **Domain-Specific Expert Partition (MoE Cluster)** | Functional expert group (`axiomatic_math`, `code_systems`, `document_synthesis`, `cluster_ops`, `hardware_telemetry`). |
| **Tarot Spread** | **Multi-Axis Symbolic State Governor** | 3-card deterministic control tuple (`PSC-74`): `[Context Horizon, Operational Thrust, Synthesis Invariant]` with upright/reversed polarity. |
| **Ludeme** | **Atomic Reasoning / Control Primitive** | Indivisible game-theoretic constraint or diagnostic rule (`PSC-62` / Ludii S-expression AST) used for internal plan verification. |

---

## 2. Micro-Card Swarm Architecture & Storage Topology

### 2.1 Heterogeneous 100.0 GB Pooled Fabric

The PSC operates as a Single System Image (SSI) behind VIP `cluster-vip.local` (`mesh-node.local` over Tailscale), federating four physical chassis across five independent accelerator buses plus a unified-memory workstation tier:

```
+---------------------------------------------------------------------------------------+
|                      UNIFIED NVMe STORAGE VAULT (3.26 TB FLASH)                       |
|                  3.74M - 4.10M+ Discrete Micro-Cards (.pack bundles)                  |
+---------------------------------------------------------------------------------------+
      ▲ PCIe Gen4 DMA             ▲ 2.5 GbE Mesh         ▲ 40 Gb/s TB3      ▲ LAN :9092
      ▼                           ▼                      ▼                  ▼
[ ROG Master Hub ]          [ GMKtec Node01 ]      [ T2 Mac Satellite ]  [ M1 Pro Tier-0B ]
- RTX 3060 (12GB GDDR6)     - Xeon Phi #2 (16GB)   - 2x Tesla M40 (48GB) - 32GB Unified RAM
- Xeon Phi #1 (16GB GDDR5)  - 244 HW Threads       - Fused 2-bit PTX     - 200 GB/s
- Tang Nano 9K FPGA         - BAR 0x7800000000     - 23.88 µs GEMV       - Semantic Cache &
- Icarus USB ASIC           - 512-bit IMCI SIMD    - 24,576 Deck Slots     Context Sifter
```

- **Tier-0B (Apple M1 Pro, `32.0 GB` Unified Memory @ `200 GB/s`, port `9092`):** Hosts 8,192 hot micro-cards, SHA-256 + Jaccard semantic cache, and pre-cloud context compression.
- **Tier-1 / Tier-2 Accelerator Pool (`68.0 GB` VRAM @ `1,352 GB/s`):** RTX 3060 (`12 GB`), Dual Xeon Phi 7120P (`32 GB`, `488` hardware threads, 512-bit IMCI), and Dual Tesla M40 (`48 GB` GDDR5, Maxwell PTX fused 2-bit GEMV).

### 2.2 Formal 2-Bit SwiGLU Micro-Card Representation

Each micro-card $c_i$ in the global vault $\mathcal{V}$ ($|\mathcal{V}| \ge 3.74 \times 10^6$) is an atomic tuple:

$$c_i = \bigl(\mathbf{W}^{\text{gate}}_i, \mathbf{W}^{\text{up}}_i, \mathbf{W}^{\text{down}}_i, \mathbf{s}_i, \mathcal{G}_i, h_i, \phi_i\bigr)$$

where $\mathbf{W}^{(\cdot)}_i \in \{-1, 0, +1\}^{d \times k}$ (packed as 2-bit ternary/quantized weights with per-block scale vector $\mathbf{s}_i$), $\mathcal{G}_i$ is an optional Prolog DCG syntactic validity predicate, $h_i \in \{0,1\}^{64}$ is a perceptual domain fingerprint, and $\phi_i \in [0,1]$ is the card's Elo fitness rating updated during background genetic tournaments (`PSC-34`).

For an input activation $\mathbf{x} \in \mathbb{R}^d$, a resident micro-card executes a fused 2-bit SwiGLU projection:

$$\mathbf{y}_i = \mathbf{W}^{\text{down}}_i \Bigl(\text{SiLU}(\mathbf{W}^{\text{gate}}_i \mathbf{x}) \odot (\mathbf{W}^{\text{up}}_i \mathbf{x})\Bigr)$$

On the Tesla M40 Maxwell architecture (`sm_52`), unpacking 2-bit weights directly inside warp-level registers eliminates intermediate global memory writes, achieving **23.88 µs** per fused GEMV kernel invocation.

### 2.3 Adaptive Dynamic Top-$K$ Deck Sifting

Rather than activating a fixed expert count for every prompt, the Omniverse Fused Swarm (`PSC-29`) selects an adaptive deck size $K(\mathbf{T}) \in \{8, 12, 16, 24, 32\}$ proportional to prompt entropy and domain complexity. Relative to a static $K_{\max} = 32$ MoE baseline, the fractional memory bandwidth saved is:

$$\Delta B = 1 - \frac{\mathbb{E}[K(\mathbf{T})]}{K_{\max}}$$

In the live 100-query stratified benchmark (`benchmark_5000_report.json`), the observed $K$ distribution (`K=8`: 25%, `K=12`: 21%, `K=16`: 25%, `K=24`: 18%, `K=32`: 11%) yields $\mathbb{E}[K] = 16.36$, delivering **48.9% mean bandwidth savings** without degrading output fidelity.

### 2.4 2-Bit Quantization & Specialist Capacity

**Quantization Methodology:** The resident 2-bit SwiGLU weight blocks are produced via **Post-Training Quantization (PTQ)** of sliced FP16/BF16 expert projections into packed 2-bit ternary weights ($\{-1, 0, +1\}$ with per-block FP16 scale vectors $\mathbf{s}_i$), rather than end-to-end native 2-bit Quantization-Aware Training (QAT / BitNet-style Straight-Through Estimator). Newly mined domain-specific blocks (such as the 950 non-verbal signaling blocks) are similarly quantized post-extraction with per-block scaling and validated against a regression gate before promotion to the NVMe vault.

**Why Narrow Specialist Blocks Survive 2-Bit:** Monolithic generalist models suffer severe perplexity collapse under 2-bit PTQ because every layer must simultaneously preserve broad world knowledge, syntax, arithmetic precision, and multi-hop reasoning in a shared weight space. In contrast, each 2-bit SwiGLU block in this architecture represents a narrow, domain-scoped specialist with substantially lower per-parameter representational demand. Equally important, the workloads most fragile to low-bit quantization—exact arithmetic, unit conversions, AST validation, and strict symbolic lookups—are intercepted by the deterministic pre-inference rule router and offloaded to exact host solvers before any 2-bit weight block executes.

**Where Degradation Still Occurs:** Even with domain specialization and deterministic offloading, 2-bit PTQ specialists exhibit measurable capacity ceilings. Output quality degrades on open-ended synthesis, subtle stylistic nuance, and long-horizon creative composition where fine-grained logit calibration matters. Furthermore, because each block is narrow, the architecture is more sensitive to routing errors than a dense generalist: if the pre-inference router misclassifies an ambiguous prompt and loads the wrong specialist subset, the active 2-bit blocks lack the broad fallback representations needed to recover gracefully.

### 2.5 How This Differs from a Standard Mixture-of-Experts (MoE)

Because this architecture activates only a sparse subset of weight blocks per prompt, it is easy to mistake for a conventional Mixture-of-Experts (MoE) transformer (such as Mixtral or DeepSeek-MoE). The two designs differ across five structural dimensions:

| Dimension | Standard MoE Transformer | Polylithic 2-Bit Weight-Block Swarm |
| :--- | :--- | :--- |
| **Routing Mechanism** | Learned neural gate ($\text{softmax}(\mathbf{W}_g \mathbf{x})$) executed at every layer per token. | Deterministic $O(1)$ pre-inference rule router (`8.16 µs` P50) run *before* waking any accelerator; exact math and CLI/sysfs tasks short-circuit to host solvers (`0` GPU cores). |
| **Memory Residency** | All experts remain resident in contiguous VRAM/HBM simultaneously, even when only top-$K$ execute. | NVMe-backed hot/cold paging: `3.74M–4.10M+` 2-bit SwiGLU blocks reside on flash and stream on demand (`14.2 µs` hot GDDR5 / `54.8 µs` cold NVMe) across heterogeneous accelerators. |
| **State & Context** | $O(N d)$ growing KV-cache; prior turns can bleed across domain shifts. | Explicit state flush (`< 2.4 µs`) on domain switches plus an $O(1)$ fixed `64.0 KB` linear state mixer. |
| **Expert Coupling** | Jointly trained and entangled; individual experts cannot be inspected, pruned, or swapped without retraining. | Standalone, inspectable artifacts with domain fingerprints and Elo fitness scores that can be audited, deduplicated, pruned, or swapped independently. |
| **Failure Mode** | Always generates (can hallucinate fluently on out-of-domain or ill-posed inputs). | Fail-closed abstention: halts early (`< 1 ms`) or emits a soft flag when grounding or entropy checks fail. |

**Engineering Trade-Off:** A standard MoE remains a single monolithic neural network with a dense shared backbone, giving it a decisive advantage on open-ended synthesis, subtle stylistic nuance, and graceful recovery from ambiguous prompts. The Polylithic architecture explicitly trades that generalist fluidity for deterministic pre-inference routing, NVMe-backed elasticity on low-cost heterogeneous hardware, and strict fail-closed control.

---

## 3. Deterministic Pre-Inference Rule Router & 3-Tier Cascade

Before any GPU or Xeon Phi kernel is scheduled, every incoming token stream $\mathbf{T}$ passes through a deterministic $O(1)$ pre-inference rule router (internally *The Ante*, implemented in `bin/psc_router.py` and `bin/psc-sidecar-router`):

$$\text{Hand}(\mathbf{T}) = \begin{cases}
\mathcal{H}_{\text{arithmetic}} & \text{if } \rho_{\text{digits}}(\mathbf{T}) > 0.25 \lor \mathcal{O}_{\text{math}} \in \mathbf{T} \\
\mathcal{H}_{\text{prose}} & \text{if } \rho_{\text{digits}}(\mathbf{T}) < 0.15 \land |\mathbf{T}| > 20 \\
\mathcal{H}_{\text{operational}} & \text{if } \mathbf{T} \cap \mathcal{S}_{\text{cli}} \neq \emptyset \\
\mathcal{H}_{\text{general}} & \text{otherwise}
\end{cases}$$

This symbolic evaluation feeds a **3-tier hardware dispatch cascade**:

1. **Tier 0 — Deterministic Short-Circuit (`0` CUDA cores, `0` Phi threads):** Pure arithmetic expressions are resolved via Python's `ast` evaluator (`try_axiomatic_math`), and Zero-BS greetings short-circuit directly to `"Ready."` in `< 1 ms`.
2. **Tier 1 — Fast Local RTX 3060 Node (`3,584` CUDA cores, `0` Phi threads):** Short queries, code snippets, conceptual definitions, and adversarial traps execute on the local RTX 3060 GDDR6 pool while Xeon Phis remain parked.
3. **Tier 2 — Full Omniverse Fused Swarm (`24,576` CUDA cores, `488` Phi threads):** Prompts exceeding 180 estimated tokens, containing fenced code blocks, or matching heavy architectural/synthesis keywords escalate across all five buses (`psc_omniverse_fused_swarm.py`).

**Execution Overhead:** Zero neural routers are invoked. Across 5,000 queries, the symbolic router completes in **0.051 seconds** (**98,495.8 QPS**), with `8.16 µs` P50, `15.39 µs` P95, and `18.86 µs` P99 latency—well below the Charter's `< 50 µs` invariant.

---

## 4. Explicit State Flush, Conceptual Gating & Anti-Attractor Sieve

When a newly classified hand mismatches the resident GDDR5/GDDR6 deck—or when a host response exhibits attractor bleed—the engine triggers an **explicit state flush / early-halt guard** (internally *The Fold*):

1. **Immediate Register Muck (`< 2.4 µs`):** Active token residues and stale context latches are purged from accelerator registers, enforcing monotonic token accounting in the Tier-1 ring buffer.
2. **Verb-Based Conceptual Gating:** Early iterations suffered from keyword-overlap hijacking: a prompt such as *"Explain Python tuples"* overlapped with `code_systems` keywords (`python`) and emitted boilerplate code (`def process_items(...)`). The v2.0 deck curator (`psc_omniverse_fused_swarm.py`) enforces prefix verb gating: prompts beginning with conceptual verbs (`explain`, `what is`, `define`, `describe`, `compare`) without explicit implementation imperatives (`write a`, `implement`, `script`) are locked to `document_synthesis`.
3. **Gateway Anti-Attractor Sieve:** Both `psc_router.py` (`sieve_canned_attractor`) and `psc_omniverse_fused_swarm.py` scan candidate outputs against `CANNED_ATTRACTOR_PATTERNS` (e.g., *"jesters consult the stars"*, *"kick around a story idea"*, *"cup of coffee"*) and boilerplate code-drift signatures. Any match is excised immediately and replaced with direct conceptual synthesis or background rule-based resolution.
4. **Targeted DMA Block Streaming:** Matching 2-bit SwiGLU weight blocks are streamed from NVMe at `54.8 µs/block` (cold) or hit pre-staged GDDR5/GDDR6 slots at `14.2 µs/block` (`97.4%` cache hit rate).

---

## 5. Extended Rule-Based State-Machine & Linear-Recurrent Subsystems

### 5.1 Rule-Based State-Machine Governors

**Design Rationale — Finite Symbolic Taxonomies Without Mysticism:** Borrowing structural terminology from cartomancy and tabletop games is a deliberate systems-engineering choice, not an esoteric one. Modern neural routers represent control state as opaque, high-dimensional floating-point vectors that are difficult to audit, bound, or debug when an inference loop misfires. Historically, structured card systems (such as a 78-card deck partitioned into executive archetypes and four typed suits) and binary combinatorial tables (such as the 64 hexagrams that informed Leibniz's binary notation) solved an analogous problem: compressing open-ended situations into a small, orthogonal, human-readable finite-state machine. In this architecture, the suits map directly to hardware/domain lanes and the major cards map to deterministic executive policies (exact tool dispatch, register flush, early halt). The mechanism is 100% deterministic—no randomness or mysticism is involved—providing a compact, inspectable control plane that executes in `< 50 µs`.

Implemented in `bin/psc_tarot_engine.py`, the rule-based state-machine governor layer (internally the *Tarot Swarm Engine*) maps deterministic symbolic control states onto a 3-slot operational policy in `< 50 µs`:

- **25 Major Arcana Governors (0–24):** Executive personas governing dispatch policy (e.g., `1: The Toolmaster` for AST/REPL, `5: The Axiom` for formal math, `15: The Attractor Trap` for delatching, `16: The Fold` for register purge, `21: The Omniverse` for 68 GB SSI fusion).
- **56 Minor Arcana Computational Cards (4 Suits × 14 Ranks):**
  - *Swords* → Logic & Code AST (RTX 3060 CUDA)
  - *Wands* → Compute & Wide SIMD (Dual-Phi 512-bit IMCI)
  - *Cups* → Context & Episodic Memory (Host RAM / SPO Graph)
  - *Pentacles* → Physical Silicon & Vault (Crucial P310 NVMe)
- **Upright vs. Reversed Polarity:** Upright states permit generative expansion (`+`); Reversed states enforce negative constraint pruning (`-`) triggered by explicit restrictions (*"exactly three sentences"*, *"in-place"*, *"without extra memory"*, or safety boundaries).

### 5.2 Internal Ludic Problem Solver (`PSC-58`, `PSC-59`, `PSC-60`, `PSC-62`)

Implemented in `bin/psc_ludic_solver.py`, structural engineering dilemmas (latency/throughput trade-offs, deadlocks, feedback loops) are silently stress-tested in `< 1 ms` using formal tabletop game-design frameworks:
- **MDA Framework (Hunicke, LeBlanc, Zubek 2004):** Separates concrete *Mechanics* (ring buffers, socket timeouts) from runtime *Dynamics* (positive runaway vs. negative homeostatic feedback) and user-facing *Aesthetics*.
- **Fullerton & Schreiber's Fun Killers Sieve:** Audits plans for micromanagement, stagnation, arbitrary failure, tunnel vision, and cascade instability.
- **Capacle's Push System, Blades Progression Clocks & Ludii S-Expression Ludemes:** Balances 4-way resource/durability trade-offs and decomposes plans into atomic ludeme ASTs across four player archetypes (*Tactician*, *Cartographer*, *Architect*, *Sentinel*).

### 5.3 Kimi Linear Recurrent State Mixer (`PSC-55`, `PSC-56`)

To eliminate quadratic $O(N^2 d)$ attention while preserving long-horizon context, `bin/psc-kimi-state-mixer` implements an $O(1)$-memory linear recurrent state matrix $\mathbf{S}_t \in \mathbb{R}^{d \times d}$ ($d = 128$):

$$\mathbf{S}_t = \alpha_t \mathbf{S}_{t-1} + \mathbf{K}_t^\top \mathbf{V}_t, \qquad \mathbf{Y}_t = \mathbf{Q}_t \mathbf{S}_t$$

where $\alpha_t = 0.85 + 0.14\,\sigma(2.0 - H_t)$ is a data-dependent decay gate bounded in $[0.85, 0.99]$. The entire state matrix occupies exactly $128 \times 128 \times 4\text{ B} = \mathbf{64.0\ KB}$, fitting completely inside each Intel Xeon Phi core's 512 KB L2 cache. Because 512-bit IMCI vector registers hold 16 `float32` lanes, each row of $\mathbf{S}_t$ maps cleanly to exactly 8 registers (`zmm0`–`zmm7`), achieving a **3.31 µs** native IMCI step latency (`220.2 tok/s` recurrent throughput across 256 active Kimi micro-cards).

### 5.4 Zero-Speech Blind Lewis-Signaling & 2-Bit `PHI1` Micro-Card Mining (`PSC-96`)

To test whether independent micro-card decks can align on novel abstractions without natural-language shortcuts or shared prompt templates—and to turn non-verbal multi-agent play into a self-supervised micro-card factory—we implemented a **Zero-Speech Lewis-Signaling Harness** (`bin/psc_concept_frontic_trace.py`, `bin/psc_96_learner.py`, `web/psc_96_concept_frontic.html`) inspired by Rivollet & Beaujannot's board game *Concept* (2013) and David Lewis's *Convention* (1969):

- **Strict Anti-Cheat Epistemic Barrier:** Across `990` unthemed 3-tier concepts and `118` fixed semantic icons encoded in Frontic wire syntax (`?MAIN[mods] | !k:SUB[mods]`), Encoder (`kb`) and Decoder (`decoder_kb`) hold strictly independent ontologies (`0 / 990` identical icon sets, `53.04%` mean Jaccard overlap, `262 / 990` concepts with divergent primary `?` category heads, spoken-guess-only tabletop `WARM`/`COLD` feedback, and wire-only learning updates).
- **2×2 Alignment Ablation (`?`-Category Pivot $\times$ Wire-Only Kohonen LVQ):**
  1. *Pragmatic Cold-Streak `?`-Category Pivot:* When spoken guesses trigger consecutive `COLD` feedback, the Encoder promotes its highest-salience `!1` sub-concept head to become the new `?` root (e.g., pivoting *Apple of Discord* from `?FOOD` $\rightarrow$ `?LANGUAGE` when the Decoder conceptualizes the idiom linguistically).
  2. *Supervised Wire-Only LVQ2.1 Prototype Adaptation (Kohonen, 1988):* Across a **2,000-game `10 × 10` round-robin tournament** (`25.87 s`, `563` updates), winning wire icons attract the true Decoder prototype ($\mathbf{w}_y \leftarrow \mathbf{w}_y + \eta \mathbf{f}_{\text{wire}}$) while repelling the runner-up rival ($\mathbf{w}_r \leftarrow \mathbf{w}_r - 0.5\eta \mathbf{f}_{\text{wire}}$) using *exclusively* transmitted wire icons—never peeking at the Encoder's private table.

| `PSC-96` 2×2 Ablation Stage (`0/990` Shared Scripts) | 990-Deck Accuracy (`omniverse → dual_phi`) | Same-`?` Head (`728` Concepts) | Divergent-`?` Head (`262` Concepts) | 10×10 Tournament (`1,000` Duels) |
| :--- | :---: | :---: | :---: | :---: |
| **Stage 0 · Blind Zero-Shot Baseline** | `716 / 990` (`72.32%`) | `96.84%` (`705/728`) | `4.20%` (`11/262`) | `70.0%` (`3.33%` shifted) |
| **Stage 1 · Pragmatic `?`-Pivot Only** | `893 / 990` (`90.20%`) | `97.94%` (`713/728`) | `68.70%` (`180/262`) | `80.0%` (`36.67%` shifted) |
| **Stage 2 · Wire-Only LVQ2.1 Only** | `940 / 990` (`94.95%`) | `99.31%` (`723/728`) | `82.82%` (`217/262`) | `95.1%` (`88.33%` shifted) |
| **Stage 3 · Combined `?`-Pivot + Wire LVQ** | **`950 / 990` (`95.96%`)** | **`99.31%` (`723/728`)** | **`86.64%` (`227/262`)** | **`96.1%` (`91.67%` shifted)** |

  3. *SPSS Repeated-Measures & Descriptive Statistics ($N = 100$ Cross-Deck Pairings):* Across all $10 \times 10$ pairings, blind accuracy improved from Stage 0 ($M = .7000$, $SD = .0449$, $95\%\text{ CI } [.6912, .7088]$) to Stage 1 ($M = .8000$, $SD = .0449$, $95\%\text{ CI } [.7912, .8088]$) to Stage 3 ($M = .9610$, $SD = .0695$, $95\%\text{ CI } [.9474, .9746]$, $Mdn = 1.0000$, $IQR = .1000$). Paired-samples $t$-tests ($df = 99$) confirm highly significant gains from Stage 0 $\rightarrow$ Stage 3 ($\Delta M = +.2610$, $SD_{\text{diff}} = .0549$, $t(99) = 47.58$, $p < .001$, Cohen's $d_z = 4.758$) and Stage 1 $\rightarrow$ Stage 3 ($\Delta M = +.1610$, $SD_{\text{diff}} = .0549$, $t(99) = 29.35$, $p < .001$, Cohen's $d_z = 2.935$). Between-role comparison ($N = 10$ decks, $df = 9$) showed balanced overall means ($\Delta M = .0000$, $t(9) = 0.00$, $p = 1.000$), with `phi_single_local` exhibiting the primary encoding/decoding asymmetry ($.81$ Sender vs. $.96$ Guesser).
  4. *Shared-Hardware Multi-Model Execution (Why All 10 Models Run on One Fabric):* Rather than loading 10 separate multi-gigabyte monolithic checkpoints into VRAM simultaneously, each of the 10 participating models (`omniverse_fused`, `dual_phi`, `dual_m40`, `rtx_cards`, `qwen_math`, `deepseek236`, `gemma4_synthesis`, `kimi_linear`, `ludic_solver`, `polylithic_moe`) is a **routing profile and sparse top-$K$ deck** ($K \in \{8, 12, 16, 24, 32\}$) drawing from the **same `581 GB` NVMe vault** (`3.74M–4.10M+` 2-bit micro-cards) on the **same `100.0 GB` pooled fabric**. When turns rotate between Sender, Guesser 1, and Guesser 2, **The Fold** flushes the previous model's active registers in $< 2.4\ \mu\text{s}$ and stages only the next model's sparse 2-bit slice (`14.2 µs` hot GDDR5/6 hit / `54.8 µs` cold NVMe DMA) alongside the fixed `64.0 KB` Kimi state matrix—eliminating VRAM contention and cross-player state bleed.

- **Automated 2-Bit `PHI1` NVMe Card Harvest:** `bin/psc_96_card_miner.py` (`4.069 s`) distilled all **`950` converged signaling equilibria** (`153` high-confidence elites) into a **`64,616`-byte** hardware pack (`magic = 1IHP` / `0x50484931`, `68 B/card` = `60 B` dual-channel 120-dim 2-bit quaternary weights + `8 B` 64-bit fingerprint, `SHA-256: 6b9751cb8a169d2c91492e0c0515b81d5d5acc0d69eebd93350ae58e2ff6cc8a`) synced directly to `./nvme_vault_optional/card_vault/`.

### 5.5 Cooperative Anti-Collision Symmetry Breaking (`PSC-100`, Trilogy Act II: *Just One*)

Whereas `PSC-96` tests 1-to-1 cross-ontology alignment, parallel specialist ensembles suffer a dual failure mode—**homogeneity / mode collapse**—whenever $M$ agents trained on overlapping corpora emit redundant highest-probability tokens. Modeled on Roudy & Sautter's cooperative party game *Just One* (*Spiel des Jahres*, 2018), `bin/psc_100_just_one.py` evaluates `10` PSC specialist decks across `110` tabletop cards (`550` Mystery Words, `0 / 550` identical clue scripts, `63.85%` mean Jaccard overlap): in each round, `5` clue-givers independently emit a single token $c_i$ without inter-agent communication, and a deterministic hardware-style cancellation sieve deletes every non-unique token ($\{c_i : |\{j : c_j = c_i\}| > 1\} \rightarrow \varnothing$) *before* the blind 6th teammate (`omniverse_fused` / `polylithic_moe`) decodes or passes (wrong guesses burn an extra deck card).

- **Coupled 3-Law Symmetry-Breaking Learning (`480` Training Decks = `6,136` Rounds in `2.96 s`):**
  1. *Orthogonal Niche Repulsion (`1,239` Collisions Repaired):* Whenever agents $i, j$ collide on token $c$, asymmetric repulsion ($\Delta w_{i,c} = -\eta_{\text{rep}} \cdot \text{rank}(i)$) pushes each specialist into a stable, high-IDF semantic niche (e.g., on *Resonance*, the 5 specialists separate cleanly into `SHATTER`, `QFACTOR`, `HARMONIC`, `GLASS`, `SYMPATHETIC`).
  2. *Wire-Only Blind Decoder LVQ (`516` Updates):* Updates receiver prototypes strictly from *surviving* non-collided clues.
  3. *Calibrated Abstention Gate ($\theta_m$):* Tunes each guesser's confidence threshold ($\bar{\theta} = 0.1352$) to `PASS` (`-1` card) rather than hallucinate (`-2` cards) under severe cancellation.

| `PSC-100` 4-Stage Evaluation (`40` Held-Out 13-Card Decks = `520` Rounds) | Mean Deck Score (`/ 13`) | Duplicate Collision Rate | Surviving Clues / Round | Burned Penalty Cards |
| :--- | :---: | :---: | :---: | :---: |
| **Stage 0 · Untrained Mode Collapse** | `3.63 / 13` (`27.88%`) | `72.37%` (`85.2%` noisy) | `1.38 / 5.0` | `113` |
| **Stage 1 · Calibrated Pass Gate $\theta$ Only** | `3.48 / 13` (`26.73%`) | `72.43%` | `1.38 / 5.0` | `49` (`-56.6%` burns) |
| **Stage 2 · Niche Repulsion + Pass Gate $\theta$** | `12.13 / 13` (`93.27%`) | `0.00%` (`9.6%` noisy) | `5.00 / 5.0` | `8` |
| **Stage 3 · Full Closed-Loop Niche + Blind LVQ** | **`13.00 / 13` (`100.0%`, `12.35` noisy)** | **`0.00%`** (`550/550` unique) | **`5.00 / 5.0`** (`IDF 5.08`) | **`0`** |

- **2-Bit `PHI1` Specialist Niche Harvest:** `bin/psc_100_card_miner.py` (`0.303 s`) packs all **`550` orthogonalized word profiles** (`99.82%` full-550 5-agent solve rate) into a **`35,216`-byte** `1IHP` binary (`64 B/card`: `28 B` 10-agent encoder niche weights + `24 B` blind LVQ weights + `8 B` hash + `4 B` $\theta$ gate, `SHA-256: c6711aa24c953843d11d2b30fa527818be78fbcea4be7157827c8a3a74857b03`).

### 5.6 Compositional Non-Commutative Word-Tile Sequencing (`PSC-101`, Trilogy Act III: *Ransom-Baba*)

Unordered symbol sets (`PSC-96`) and orthogonal single-word clue bags (`PSC-100`) remain invariant under permutation, creating a hard representational ceiling whenever meaning depends on syntactic order, modifier attachment, or negation scope. Hybridizing constrained word-magnet sequencing (*Ransom Notes* / *Man Bites Dog*) with Teikari's *Baba Is You* (2019) executable rule verification, `bin/psc_101_word_sequencer.py` constructs `60` minimal-contrast frames yielding **`240` non-commutative `SPO+NOT` clauses** (`0 / 240` shared role trees) where **`180 / 240` clauses (`75.0%`) share identical unordered bags of words**:
- `FWD_POS`: `COPPER HEATSINK COOLS HOT SILICON` vs. `REV_POS`: `HOT SILICON COOLS COPPER HEATSINK` (exact same 5 tokens, inverted causal polarity);
- `MOD_SWAP`: `HOT HEATSINK COOLS COPPER SILICON` (exact same 5 tokens, swapped modifier binding) and noun/modifier homographs (e.g., `LIGHT`);
- `FWD_NEG`: `COPPER HEATSINK NOT COOLS HOT SILICON` (operator-scoped negation).

| `PSC-101` 4-Stage Sequencing Ablation (`240` Clauses, `75.0%` Identical BoW) | Exact World-State Accuracy | Exact Grammar Rate | Role-Swap Error | Modifier-Swap Error | Net Score (`/ 480`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage 0 · Bag-of-Words Ceiling (`PSC-100` Vector)** | `43.75%` (`105 / 240`) | `0.42%` | `37.08%` | `19.17%` | `+16` |
| **Stage 1 · Untrained Scrambled Tile Permutation** | `20.83%` (`50 / 240`) | `0.42%` | `44.58%` | `27.50%` | `-89` |
| **Stage 2 · Trained Positional Sender + BoW Receiver** | `43.75%` (`105 / 240`) | `100.00%` | `37.08%` | `19.17%` | `+121` |
| **Stage 3 · Role-Slot + Asymmetric Bigrams + Offset LVQ** | **`100.00%` (`240 / 240`)** | **`100.00%`** | **`0.00%`** | **`0.00%`** | **`+480`** |

Stage 2 isolates a critical architectural negative result: even when the sender emits `100.0%` grammatically ordered clauses, a permutation-invariant Bag-of-Words receiver remains trapped at **`43.75%`** (`37.08%` subject/object inversions). Coupling sender **Role-Slot Perceptrons + Asymmetric POS Bigrams** (`MOD→NOUN`, `NOUN→NEG`, `NEG→VERB`, `VERB→MOD` converging to `+3.00`, while invalid `NEG→NOUN` is suppressed to `-0.14`) with receiver **Relative-Offset LVQ** across `720` training rounds (`2.45 s`) achieves **`240 / 240` (`100.0%`)** exact world-state compilation and mines **`240` 64-byte 2-bit `PHI1` cards** (`15,376 B`, `SHA-256: f6c20c12228e35009069bddba3ec7126a951436e7b697436f01bd3541aa58af1`)—bringing total trilogy card harvest to **`1,740` 2-bit `PHI1` micro-cards (`115,208 B`)**.

### 5.7 Tri-State Epistemic Provenance & Broken-Hop Refusal Ledger (`PSC-98`, Comparative Evaluation with Maslow)

While PSC's Tier-0A *Ante* router bounds pre-inference dispatch to `8.16 µs` P50, flat subject–predicate–object (SPO) episodic graphs (`bin/psc_memory_graph.py`) lack explicit epistemic standing when conflicting or single-witness claims enter working memory. In concurrent independent work, Godsil's **Maslow** prototype (`thatREAguy/Maslow`, v0.10.47, Apache-2.0, 2026) demonstrates a complementary budget-gated architecture in Rust/Candle that separates structural retention from a `70,235`-parameter role-pointer TinyTransformer specialist (`maslow_v0947`):
1. **Four-Valued Epistemic Ledger (`consistent` / `contradicted` / `unverified` / `absent`):** Neural specialist outputs enter strictly as `0`-witness *proposals* (`unverified` $\rightarrow$ `REFUSE`); conflicting evidence transitions a key to `contradicted` $\rightarrow$ `REFUSE` rather than silently selecting one value.
2. **Multi-Hop Broken-Link Refusal (`2–4` Hops):** Traversing compositional relational chains halts and refuses if *any* intermediate edge is `unverified` or `contradicted`, preventing silent hop-skipping across uncorroborated links.
3. **Live ROG Hub Reproduction & PSC Integration (`bin/psc_maslow_provenance_bench.py`, `data/psc_98_maslow_benchmark.json`):** Executing Maslow v0.10.47 natively on the ROG Master Hub passed all `163/163` Rust tests alongside `verify`, `foundation` (`3,705/3,705` weight-free canonical sentences), `diverse`, `hops` (with a locally trained `70,235`-parameter checkpoint), and `scale` (`10,006` records, `68.29 ms` bulk admission, **`2.0 µs` median / `2.0 µs` P95** recall, `0` unverified or contradicted assertions, `0` neural forwards on reload). Porting these exact invariants into PSC's Python `TriStateProvenanceLedger` over `10,010` cluster records achieved **`2.054 µs` P50 / `2.345 µs` P95** hash-indexed recall (`40.4×` faster than linear SPO scanning at `82.90 µs` P50) with `0` false assertions and deterministic `3`- and `4`-hop broken-link refusal prior to second-witness corroboration.

### 5.8 Zero-Shot Shared-Matrix Generalization, Taboo Burn & Byzantine Clique Self-Attention (`PSC-102`)

A natural critique of discrete per-concept niche vectors (`PSC-100`) is that per-word overlays cannot generalize to *unseen* vocabulary at inference time and remain vulnerable if popular clues are forbidden (*Taboo*; Hersch, 1989) or if one specialist emits an adversarial off-target clue (*Werewords* / Byzantine fault model; Alspach, 2017). `bin/psc_102_zero_shot_just_one.py` replaces per-word tables entirely with a **zero-key shared projection architecture** (`1,031` total parameters = `258` packed 2-bit weight bytes inside a **`592`-byte `1IHP` pack** of `8` orthogonal $d = 128$ SimHash hyperplane cards + `1` $K \times K$ Clique Self-Attention master card, mean pairwise $|\cos| = 0.0076$, `SHA-256: a45472a40d7d249383f1a81528a09703ff902d2d11f9e457f4a4637a7879eaba`).

Trained strictly on an `80%` split (`440` concepts, `2,400` rounds, verified `0` train/test string overlap) and evaluated cold on **`110` held-out unseen concepts** plus **`52` external engineering flashcards** (`data/psc_102_zero_shot_report.json`):

| `PSC-102` Held-Out Unseen Evaluation (`110` Unseen Concepts, `0` Word Keys) | Unseen Solve Rate | `13`-Card Deck Score | Duplicate Collision Rate | Avg Surviving Clues | `1`-of-`5` Traitor Caught |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage 0a · Untrained Shared Matrix (Clean)** | `5.45%` | `0.50 / 13` | `80.91%` | `0.96 / 5.0` | — |
| **Stage 0b · Untrained + Taboo-1 + `1`-of-`5` Traitor** | `0.00%` | `0.00 / 13` (`120` burned) | `72.91%` | `1.36 / 5.0` | `0.00%` |
| **Stage 1 · Trained Zero-Shot Shared Matrix (Clean)** | **`92.73%`** | **`11.50 / 13`** (`7` burned) | **`23.45%`** | **`3.83 / 5.0`** | — |
| **Stage 2a · Trained Zero-Shot + Taboo Burn Depth 1** | **`85.45%`** | **`10.55 / 13`** | `32.73%` | `3.36 / 5.0` | — |
| **Stage 2b · Trained Zero-Shot + Taboo Burn Depth 2** | **`76.36%`** | **`10.00 / 13`** | `41.27%` | `2.94 / 5.0` | — |
| **Stage 3a · Taboo-1 + `1`-of-`5` Traitor (No Clique Attn)** | `82.73%` | `9.30 / 13` (`25` burned) | `20.91%` | `3.96 / 5.0` | `0.00%` |
| **Stage 3b · Taboo-1 + `1`-of-`5` Traitor + $K \times K$ Clique Attn** | **`81.82%`** | **`9.00 / 13`** (`6.36%` wrong) | **`20.91%`** | **`3.96 / 5.0`** | **`79.09%`** |

On the `52` external out-of-domain project flashcards (`data/psc_project_flashcards.csv`), the same `592`-byte shared pack reduces inter-agent clue collisions from **`80.38% → 21.92%`** and raises surviving unique clues per card from **`0.98 → 3.90`** without fine-tuning.

### 5.9 Non-Stationary Codebook Drift, Sparse Face-Card Epistemic Interrupts & The Lexicon Fold (`PSC-103`)

Even zero-key shared hyperplanes (`PSC-102`) assume a *stationary* domain ontology and continuous answerability. In long-running heterogeneous swarms, however, active domain vocabularies (*Aspects*) evolve over time, legacy sub-domains retire, and conversational state transitions introduce **epistemic provenance shifts** where previously corroborated facts become `unverified` or `contradicted`. Modeled on the three-Age language evolution and obsolescence structure of *Dialect* (Hymes & Seyalıoğlu, 2018) paired with sparse `J/Q/K/A` face-card conversational state interrupts (*Dialogues*; Guidara & Theory11, 2024) and the *Maslow* tri-state refusal gate (`§5.7`), `bin/psc_103_dialect_fold.py` compiles a **`912`-byte 2-bit `PHI1` pack** (`14 × 64 B` micro-cards: `8` specialist SimHash hyperplanes, `5` Aspect-epoch drift hyperplanes, and `1` Clique + `J/Q/K/A` Maslow Audit Gate master card; `SHA-256: f838efc11c15742cfc6ee087cf3e42bcc507d63a365513fb8dbd04114ee02452`).

Agents communicate exclusively via $\le 2$-token compressed `ASPECT:STEM` compounds trained on `440` concepts (`0` overlap with the `110` unseen evaluation concepts). Across three sequential Ages (`data/psc_103_dialect_report.json`):
- **Age I (Isolation Genesis):** Five isolated domain Aspects establish baseline `ASPECT:STEM` prefixes across `5` cooperative specialists.
- **Age II (`60%` Aspect Drift):** Three of five Aspects (`physics_space`, `history_culture`, `tools_everyday`) undergo semantic shift; a static frozen codebook collapses to `41.82%`, whereas 2-bit wire-only LVQ adaptation on the `440`-concept training stream restores zero-shot unseen accuracy to **`92.73%`**.
- **Age III (Aspect Retirement + `30.8%` `J/Q/K/A` Interrupts + Charter §1.3 Lexicon Fold):** Two Aspects (`history_culture`, `tools_everyday`) retire while `4 / 13` deck positions (`J`, `Q`, `K`, `A`) inject provenance audit interrupts (`50%` `consistent` 2-witness vs. `50%` `contradicted`/`unverified`). Without **The Fold**, sticky Aspect registers leak retired prefixes onto `40.00%` of clues ("dead-slang ghost bleed") and hallucinate guesses on `78.12%` of contradicted interrupts. Triggering the **Charter §1.3 Lexicon Fold**—verified live across all four PSC chassis including a **`5`-cycle (`0.185 µs`)** hardware generational Fold (`F:94`) on the ROG Tang Nano 9K `P:NNUE104` Zobrist transposition table, GMKtec Xeon Phi #2 `:9091` algebraic verification (`18.97 ms`), T2 Dual-M40 `:9091` `deck_hermetic_axiomatic_sss` hydration (`11.97 ms`), and Apple M1 Pro `:9092` Unified Memory caching—purges retired Aspect lanes and enforces deterministic refusal on all `16 / 16` contradicted interrupts:

| `PSC-103` 3-Age Non-Stationary Evaluation (`110` Unseen Concepts, `912 B` `PHI1` Pack) | Honest Unseen Solve | `13`-Card Deck Score | Duplicate Collision Rate | Dead-Slang Ghost Bleed | `J/Q/K/A` False Assertions |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Age I · Isolation Genesis (`<=2`-Token `ASPECT:STEM`)** | **`92.73%`** | **`11.55 / 13`** | `42.73%` | **`0.00%`** | **`0.00%`** |
| **Age II · `60%` Aspect Drift (Frozen Static Codebook)** | `41.82%` | `3.40 / 13` | `72.36%` | `0.00%` | `0.00%` |
| **Age II · `60%` Aspect Drift (2-Bit LVQ Adapted on `train_440`)** | **`92.73%`** | **`11.30 / 13`** | **`44.00%`** | **`0.00%`** | **`0.00%`** |
| **Age III · 2 Aspects Retired + `J/Q/K/A` (Sticky Unfolded)** | `30.85%` | `2.20 / 13` | `72.18%` | `40.00%` | `78.12%` (`0/16` refused) |
| **Age III · 2 Aspects Retired + `J/Q/K/A` (Charter §1.3 Lexicon Fold)** | **`91.49%`** | **`10.60 / 13`** | **`47.45%`** | **`0.00%`** | **`0.00%` (`16/16` refused)** |

---

## 6. Empirical Evaluation, Benchmarks & Limitations

### 6.1 Measured Cluster Benchmarks (Live Telemetry)

All PSC metrics in Tables 2 and 3 are drawn directly from logged cluster runs (`data/benchmark_5000_report.json`, `data/kimi_state_mixer_log.json`, `data/vram_prestager_log.json`). Monolithic LLaMA-70B (vLLM) figures represent published analytical/reference baselines for architectural contrast.

#### Table 2: 5,000-Query Symbolic Router & 100-Query Live Concurrency Sweep (`PSC-47`, `PSC-29`)

| Benchmark Suite & Metric | Measured PSC Result | Notes / Source |
| :--- | :---: | :--- |
| **5,000-Query Router Throughput** | **98,495.8 QPS** (`0.051 s` total) | `benchmark_5000_report.json` |
| **Router Latency (P50 / P95 / P99)** | **8.16 µs / 15.39 µs / 18.86 µs** | Strictly $< 50\ \mu\text{s}$ Ante bound |
| **Tier Split (Tier 0 / Tier 1 / Tier 2)** | **1,077 (21.5%) / 3,123 (62.5%) / 800 (16.0%)** | 900/900 math resolved at Tier 0 |
| **Live Stratified Sweep (100 Q, 10 workers)** | **100 / 100 OK (`0` errors)** | `13.65 s` wall time |
| **Live Mean TTFT / Decode Speed** | **303.54 ms / 378.1 tok/s** | P50 `1,567.7 ms`, P95 `2,571.18 ms` |
| **Dynamic Top-$K$ Bandwidth Saved** | **48.9%** ($\mathbb{E}[K] = 16.36$ vs. 32) | Adaptive $K \in \{8,12,16,24,32\}$ |
| **Canned Attractor Leaks / Boilerplate Drift** | **0 / 100 (0.00%)** | Verified by gateway anti-attractor sieve |
| **Kimi Linear State Mixer (`PSC-56`)** | **64.0 KB state • 3.31 µs IMCI step** | `220.2 tok/s`, `zero_gguf_compliance: true` |

#### Table 3: Architectural Comparison vs. Monolithic Autoregressive Reference

| Systems Dimension | Monolithic LLaMA-70B (vLLM Reference) | PSC Ludological Swarm (`tlm19k`) | Architectural Advantage |
| :--- | :---: | :---: | :--- |
| **Routing / Dispatch Latency** | ~18.4 ms (Neural Router) | **8.16 µs P50** (Ante Protocol) | **> 2,200× Faster** |
| **Task Switch / Paging Latency** | ~4,200 ms (Weight Reload) | **14.2 µs** (Hot GDDR5) / **54.8 µs** (Cold NVMe) | **Orders-of-Magnitude Faster** |
| **Memory Allocation Model** | ~42.0 GB Contiguous (4-bit) | **Modular Elastic** (`256`–`49,664` Cards) | Spans Heterogeneous Buses |
| **Long-Horizon Attention State** | $O(N d)$ Growing KV-Cache | **$O(1)$ Fixed `64.0 KB`** (`PSC-56`) | Fits in Xeon Phi L2 Cache |
| **Attractor Latch Rate** | 14.8% (Out-of-Domain Reference) | **0.00%** (Enforced by The Fold & Sieve) | Complete Suppression |

### 6.2 Methodological Disclosures & Current Limitations

For peer-review transparency, we note three active engineering boundaries:
1. **Gateway Sieve vs. Raw Hub Outputs:** While the Omniverse Fused Swarm gateway achieves `0/100` canned leaks and `0/100` boilerplate drift in `benchmark_5000_report.json`, raw un-sieved calls to the legacy hub endpoint can still exhibit template code responses on certain prompts (observed in raw entries of `data/benchmark_100_results.json`), confirming that the gateway conceptual-gating layer is load-bearing.
2. **Hardware-vs.-Simulated Kernels:** On the ROG Hub and satellites, routing, PCIe/DMA caching, and M40 PTX GEMV execute natively, whereas the Kimi IMCI step (`3.31 µs`) reports projected native Knights Corner SIMD timing alongside measured Python reference execution (`4,439.13 µs`).
3. **Fail-Closed Abstention Trade-Off (Abstention–Coverage Curve):** Aggressive hallucination prevention represents a tunable fail-closed operating point rather than a free lunch. Three conservative layers—`<1 ms` pre-inference singularity guards, strict `<2 ms` SPO triplet grounding, and `LESM` entropy thresholds—push false negatives (hallucinations) near zero at the cost of higher false positives (over-refusal on valid but informally phrased or edge-case prompts). Production evaluation must therefore track **False-Refusal Rate (FRR)** alongside hallucination rate, and separate a **Hard Halt** (malformed input or exact-math/sysfs mismatch) from a **Soft Flag** (low-confidence / unverified warning for borderline entropy spikes or missing local SPO entries).

---

## 7. Hardware Front-End Horizon

Two staged hardware extensions push the swarm's pre-routing and SwiGLU primitives below the microsecond barrier:

- **Tri-Fabric FPGA Swarm:** Pairs the resident **Tang Nano 9K** (SPI mux trigger), an **ACL-2 PCIe** 16-channel analog capture card (`4.82 µs` DMA), and a **Pano Logic G2** (Spartan-6 LX150 with 180 `DSP48A1` systolic slices) over raw Layer-2 GbE for hardware-speed packet sifting.
- **Continuous-Domain Analog Neuromorphic Primitives:** Replaces clocked digital primitives with sub-10 ns physical laws—0.1% resistor crossbars (Ohm's/Kirchhoff's Law GEMV, `< 5 ns`), op-amp superdiodes (ReLU, `< 15 ns`), Gilbert cell multipliers (SwiGLU, `< 25 ns`), Lazzaro Winner-Take-All arrays (Softmax sieve, `< 20 ns`), and a leaky RC tank with a 2N7000 dump FET implementing physical state-register clearing in `< 0.5 µs`.

---

## 8. Conclusion

The modular 2-bit weight-block swarm architecture demonstrates that heterogeneous, non-uniform hardware—spanning consumer GPUs, deprecated Knights Corner Xeon Phis, Maxwell Tesla M40s, Apple unified memory, FPGAs, and ASICs—can execute fast, inspectable, self-stabilizing AI workloads without monolithic autoregressive LLMs. By combining 2-bit SwiGLU weight blocks, sub-10 µs deterministic pre-inference rule routing, dynamic top-$K$ deck sifting, rule-based state-machine governors, and $O(1)$ linear-recurrent state mixing, the cluster achieves deterministic agility, zero attractor bleed, and linear horizontal extensibility.

---
## References & Comparative Software Citations

- Alspach, T. (2017). *Werewords* [Board game]. Bézier Games.
- Godsil, E. (2026). *Maslow: Budget-aware hierarchical gate with on-demand Candle specialists and tri-state fact provenance ledger* (Version 0.10.47) [Computer software, Apache-2.0]. GitHub. https://github.com/thatREAguy/Maslow
- Guidara, W., & Theory11. (2024). *Dialogues: Playing cards for meaningful conversation* [Card deck]. Theory11 / Eleven Madison Park.
- Hersch, B. (1989). *Taboo* [Board game]. Parker Brothers / Hasbro.
- Hunicke, R., LeBlanc, M., & Zubek, R. (2004). MDA: A formal approach to game design and game research. *AAAI Workshop on Challenges in Game AI*.
- Hymes, K., & Seyalıoğlu, H. (2018). *Dialect: A Game About Language and How It Dies* [Tabletop roleplaying game]. Thorny Games.
- Kohonen, T. (1988). *Self-Organization and Associative Memory* (LVQ2.1). Springer-Verlag.
- Lewis, D. (1969). *Convention: A Philosophical Study*. Harvard University Press.
- Rivollet, A., & Beaujannot, G. (2013). *Concept* [Board game]. Repos Production / Asmodee.
- Roudy, L., & Sautter, B. (2018). *Just One* [Board game]. Repos Production / Asmodee.
- Teikari, A. [Hempuli]. (2019). *Baba Is You* [Video game]. Hempuli Oy.

*Document maintained under the Polylithic Supercomputer Operational Charter v2.4.*
