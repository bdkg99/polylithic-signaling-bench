# polylithic-signaling-bench

Reference benchmark suite, 2-bit micro-card miners, and self-contained browser simulators for the **5-Part Ludological Signaling, Zero-Shot & Non-Stationary Dialect Fold Suite** (`PSC-96`, `PSC-100`, `PSC-101`, `PSC-102`, and `PSC-103`), accompanying [Polylithic Working Paper 01 (v2.4)](docs/paper_01_ludological_micro_card_swarm.md).

* **Act I (`PSC-96` · *Concept* Non-Verbal Alignment):** https://polylithic.io/demos/psc_96_concept_frontic
* **Act II (`PSC-100` · *Just One* Anti-Collision Swarm):** https://polylithic.io/demos/psc_100_just_one
* **Act III (`PSC-101` · *Ransom-Baba* Word-Tile Sequencer):** https://polylithic.io/demos/psc_101_word_sequencer
* **Act IV (`PSC-102` · Zero-Shot Generalization, *Taboo* Burn & Byzantine *Werewords* Sieve):** https://polylithic.io/demos/psc_102_zero_shot_arena
* **Act V (`PSC-103` · *Dialect* 3-Age Codebook Drift, `J/Q/K/A` Provenance Audits & Lexicon Fold):** https://polylithic.io/demos/psc_103_dialect_arena
* **475-Game Concept Relationship Graph Inspector:** https://polylithic.io/demos/psc_96_relationship_map
* **Project Lab & Working Papers:** https://polylithic.io/

---

## Prior Work & Attribution

This three-stage benchmark builds upon foundational work in tabletop and puzzle game design, philosophy of language, and prototype learning:

* **Act I — Non-Verbal Icon Grammar (`PSC-96`):** Modeled on ***Concept*** by **Alain Rivollet** & **Gaëtan Beaujannot** (*Repos Production / Asmodee*, 2013), which introduced hierarchical `?` main-concept and `!` sub-concept markers.
* **Act II — Cooperative Duplicate Cancellation (`PSC-100`):** Modeled on ***Just One*** by **Ludovic Roudy** & **Bruno Sautter** (*Repos Production / Asmodee*, 2018; *Spiel des Jahres* 2019), where identical clues independently written by teammates annihilate before reaching the blind guesser.
* **Act III — Constrained Word-Tile Sequencing & Executable Rules (`PSC-101`):** Hybridizes word-magnet sentence construction (*Ransom Notes* / *Man Bites Dog*) with **Arvi Teikari** (*Hempuli*)'s ***Baba Is You*** (2019) executable `SPO+NOT` world-state semantics.
* **Act IV — Zero-Shot Taboo Burn & Byzantine Clique Sieve (`PSC-102`):** Combines progressive clue bans (***Taboo***; **Brian Hersch**, 1989) with `1`-of-`5` adversarial impostor clues (***Werewords***; **Ted Alspach**, 2017) inside a `592`-byte shared 2-bit projection pack (`0` word keys).
* **Act V — Non-Stationary Codebook Drift & Face-Card Epistemic Audits (`PSC-103`):** Modeled on three-Age language evolution and obsolescence in ***Dialect: A Game About Language and How It Dies*** (**Kathryn Hymes** & **Hakan Seyalıoğlu**, *Thorny Games*, 2018) paired with sparse `J/Q/K/A` conversational state interrupts (***Dialogues***; **Will Guidara** & *Theory11*, 2024) and Charter §1.3 register folding.
* **Theoretical Foundations:** Formal signaling coordination follows **David K. Lewis**, *Convention* (1969); wire-only boundary updates adapt **Teuvo Kohonen**'s *LVQ2.1* (1988); calibrated pass-gate abstention (`θ`) and tri-state contradiction refusal build on **Elijah Godsil**'s *Maslow* provenance gate (2026). *(`polylithic-signaling-bench` is an independent, non-commercial research benchmark unaffiliated with commercial game publishers.)*

---

## Why Five Acts? (The Representational Progression)

Each stage isolates a structural failure mode of modular multi-agent AI under strict epistemic separation (`0` shared clue tables, parse trees, or unseen test keys):

| Suite Act | Game Mechanic & Scale | Failure Mode Isolated | Baseline → Coupled Learning | 2-Bit `PHI1` Pack |
| :--- | :--- | :--- | :---: | :---: |
| **I · `PSC-96`** (*Concept*) | `990` concepts · `118` symbols (`0/990` shared scripts) | **Shifted Ontological Root Cliff** (`3.82%` when `?` heads differ) | **`72.32% → 96.16%`** (`3.82% → 86.26%` shifted) | `950` cards (`64.6 KB`) |
| **II · `PSC-100`** (*Just One*) | `550` words · `5` parallel specialists (`0/550` shared scripts) | **Homogeneous Mode Collapse** (`72.37%` duplicate clue annihilation) | **`3.63 → 13.00 / 13`** (`72.4% → 0.0%` det. / `9.6%` noisy dupes) | `550` cards (`35.2 KB`) |
| **III · `PSC-101`** (*Ransom-Baba*) | `240` `SPO+NOT` clauses · `60` frames (`75.0%` identical BoW) | **Permutation-Invariant BoW Ceiling** (`43.75%` cap on role swaps) | **`43.75% BoW / 20.83% raw → 100.0%`** (`240 / 240`) | `240` cards (`15.4 KB`) |
| **IV · `PSC-102`** (*Zero-Shot + Byzantine*) | `440` train / `110` unseen (`0` word keys) + `1`-of-`5` traitor | **Lookup Memorization & Adversarial Clues** (`5.45%` unseen / `0%` traitor catch) | **`5.45% → 92.73%` unseen** (`79.09%` traitor catch) | `9` shared cards (`592 B`) |
| **V · `PSC-103`** (*Dialect + J/Q/K/A Fold*) | `3` Ages (`60%` Aspect drift, `2` retire) + `30.8%` `J/Q/K/A` audits | **Dead-Slang Ghost Bleed & Contradicted Hallucination** (`40.0%` bleed / `78.1%` false claims) | **Age-III `30.85% → 91.49%`** (`0.0%` ghost bleed, `16/16` contradicted refused) | `14` shared cards (`912 B`) |

---

## Quick Start (Zero External Dependencies)

Requires only **Python 3.7+** (standard library only; zero `pip` packages or API keys).

### 1. Verify Epistemic Barriers & Print All Three Ablation Tables (~10s)

```bash
python3 reproduce_ablation.py
```

### 2. Re-Run Full Closed-Loop Training & CLI Traces from Scratch

```bash
# Act I (PSC-96): Shannon entropy trace & 2-bit GPU vs. 512-bit Xeon Phi duel
python3 bin/psc_concept_frontic_trace.py --audit-barrier
python3 bin/psc_concept_frontic_trace.py --trace "Bloom Filter"

# Act II (PSC-100): 5-agent Just One symmetry-breaking tournament & word trace
python3 bin/psc_100_just_one.py --audit-barrier
python3 bin/psc_100_just_one.py --demo-word "Resonance"
python3 bin/psc_100_just_one.py --tournament --train-decks 480 --eval-decks 40

# Act III (PSC-101): 240-clause non-commutative Ransom-Baba tournament & frame trace
python3 bin/psc_101_word_sequencer.py --demo-card 1
python3 bin/psc_101_word_sequencer.py --tournament --train-rounds 720

# Act IV & V (PSC-102 / PSC-103): Zero-key shared 2-bit hyperplanes & 3-Age Dialect Lexicon Fold
python3 bin/psc_102_zero_shot_just_one.py --audit-zero-leakage
python3 bin/psc_103_dialect_fold.py --eval-only --offline
python3 bin/psc_103_dialect_fold.py --demo-word "Abacus"
```

### 3. Interactive Self-Contained Browser Simulators

Open any file in `web/` directly in a browser (zero server required):
* [`web/psc_96_concept_frontic.html`](web/psc_96_concept_frontic.html) — *Concept* AI Spectator Table & 3-mode non-verbal signaling arena
* [`web/psc_100_just_one.html`](web/psc_100_just_one.html) — *Just One* 5-specialist anti-collision arena (`A/B Duel`, `Live Learn`, & human play)
* [`web/psc_101_word_sequencer.html`](web/psc_101_word_sequencer.html) — *Ransom-Baba* word-magnet sequencer (`BoW vs. Sequencer` live contrast)
* [`web/psc_102_zero_shot_arena.html`](web/psc_102_zero_shot_arena.html) — Zero-shot unseen 592B shared-matrix arena (*Taboo* clue burn + 1-of-5 Byzantine impostor sieve)
* [`web/psc_103_dialect_arena.html`](web/psc_103_dialect_arena.html) — 3-Age *Dialect* codebook drift, `J/Q/K/A` provenance audit & Lexicon Fold arena (`912 B` 2-bit pack)
* [`web/psc_96_relationship_map.html`](web/psc_96_relationship_map.html) — 60-concept / 150-edge interactive LVQ relationship graph

---

## License

MIT License · Copyright (c) 2026 Baruch Gurwitz
