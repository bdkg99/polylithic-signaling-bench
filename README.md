# polylithic-signaling-bench

Reference benchmark and client-side simulator for **non-verbal Lewis signaling across disjoint concept ontologies** (`PSC-96`), accompanying [Polylithic Working Paper 01](docs/paper_01_ludological_micro_card_swarm.md).

* **Live browser simulator:** https://polylithic.io/demos/psc_96_concept_frontic.html
* **Concept relationship map & weight tuner:** https://polylithic.io/demos/psc_96_relationship_map.html
* **Project notes:** https://polylithic.io/

---

## Prior Work & Attribution

This benchmark builds directly upon foundational work in tabletop game design, philosophy of language, and prototype learning:

* **Tabletop Icon Grammar:** Modeled on the board game ***Concept***, designed by **Alain Rivollet** and **Gaëtan Beaujannot** and published by **Repos Production** (Asmodee, 2013), which introduced non-verbal communication via a hierarchical `?` main-concept marker, `!` sub-concept markers, and modifier icons. *(`polylithic-signaling-bench` is an independent, non-commercial research benchmark using original text categories and Unicode glyphs, unaffiliated with Repos Production or Asmodee.)*
* **Signaling Games:** Formal coordination framing follows **David K. Lewis**, *Convention: A Philosophical Study* (Harvard University Press, 1969).
* **Prototype Adaptation:** Wire-only post-episode boundary updates adapt **Teuvo Kohonen**'s Learning Vector Quantization (*LVQ*, 1988).

**Specific contributions of this repository:** (1) Constructing a 990-concept disjoint-ontology benchmark (`0 / 990` shared scripts, `53.04%` mean Jaccard overlap) with an automated anti-cheat barrier audit; (2) characterizing the `3.82%` shifted-root failure cliff when agents disagree on top-level ontological types; and (3) combining intra-episode pragmatic `?`-category pivoting with wire-only LVQ across quantized hardware profiles (`72.32% → 96.16%`).

---

## Problem Statement

When two modular AI agents maintain separate internal concept representations (`0 / 990` shared clue tables, `53.04%` mean feature Jaccard overlap), can they reliably identify **990 open-domain concepts** (science, computing, history, everyday objects, and idioms) over a restricted channel of **118 fixed non-verbal board-game symbols** with zero natural language?

Empirically, naive strict-hierarchy decoding exhibits a sharp failure cliff whenever the sender and receiver categorize a concept under different top-level ontological roots (`262 / 990` concepts, e.g., *Bloom Filter* typed as `?CODE` by the sender vs. `?MATH` by the receiver): accuracy drops from **96.98%** on shared roots to **3.82%** on shifted roots.

Combining **pragmatic root-category pivoting** with **wire-only Learning Vector Quantization (LVQ)**—updating receiver prototypes strictly from observed symbol packets without inspecting sender tables—recovers shifted-root accuracy to **86.26%** and lifts overall 990-concept accuracy from **72.32% to 96.16%**.

---

## Quick Start (Zero External Dependencies)

Requires only **Python 3.7+** (standard library only; no `pip` packages or API keys).

### 1. Reproduce the 990-Concept 2×2 Ablation (~10 seconds)

```bash
python3 reproduce_ablation.py
```

Expected output:

| Configuration | Overall (`990`) | Same-Root (`728`) | Shifted-Root (`262`) |
| :--- | :---: | :---: | :---: |
| Strict Root + Unlearned | `716 / 990` (`72.32%`) | `706 / 728` (`96.98%`) | `10 / 262` (`3.82%`) |
| Strict Root + Wire LVQ | `819 / 990` (`82.73%`) | `726 / 728` (`99.73%`) | `93 / 262` (`35.50%`) |
| Pragmatic Pivot + Unlearned | `894 / 990` (`90.30%`) | `707 / 728` (`97.12%`) | `187 / 262` (`71.37%`) |
| **Pragmatic Pivot + Wire LVQ** | **`952 / 990` (`96.16%`)** | **`726 / 728` (`99.73%`)** | **`226 / 262` (`86.26%`)** |

### 2. Audit the Epistemic Barrier

Verifies that the sender lexicon and receiver knowledge base share zero identical scripts, pass zero target strings across the channel, and use independent weighting:

```bash
python3 bin/psc_concept_frontic_trace.py --audit-barrier
```

### 3. Trace Individual Concepts & Multi-Profile Duels

```bash
# Step-by-step Shannon entropy trace for a single concept
python3 bin/psc_concept_frontic_trace.py --trace "Bloom Filter"

# Head-to-head duel between 2-bit GPU profile and 512-bit vector profile
python3 bin/psc_concept_frontic_trace.py --duel m40_ptx_2bit phi_dsvr_ring --use-learned

# 10x10 hardware-profile round-robin tournament
python3 bin/psc_concept_frontic_trace.py --tournament 500
```

### 4. Interactive Browser Simulator

Open [`web/psc_96_concept_frontic.html`](web/psc_96_concept_frontic.html) directly in any browser (or visit https://polylithic.io/demos/psc_96_concept_frontic.html) to play Human → AI, AI → Human, or inspect live AI-vs-AI symbol packets.

---

## Repository Layout

* `reproduce_ablation.py` — Standalone reproduction script for the 4-way 990-concept ablation table.
* `bin/psc_concept_frontic_trace.py` — 118-icon protocol parser, epistemic barrier audit, pragmatic decoder, and CLI harness.
* `bin/psc_96_learner.py` — Wire-only margin perceptron / LVQ prototype updater and 10×10 round-robin tournament engine.
* `data/psc_96_lexicon_990.json` — Disjoint sender clue graphs and receiver feature distributions across 990 concepts and 110 tabletop cards.
* `data/psc_96_learned_deltas.json` — Bounded `[-1.20, +1.20]` wire-only LVQ delta overlay from 2,000 tournament rounds.
* `web/psc_96_concept_frontic.html` — Self-contained AI Spectator Table & 3-mode signaling simulator with live paper-grounding guide.
* `web/psc_96_relationship_map.html` — Interactive React Flow 60-concept / 150-edge relationship graph & weight tuner across 475 logged games.
* `docs/paper_01_ludological_micro_card_swarm.md` — Accompanying working paper.

---

## License

MIT License · Copyright (c) 2026 Baruch Gurwitz
