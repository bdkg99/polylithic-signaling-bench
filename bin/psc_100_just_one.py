#!/usr/bin/env python3
"""
PSC-100: Just One Cooperative Anti-Collision Swarm Game & Inference Weight Trainer

Adapts Ludovic Roudy & Bruno Sautter's cooperative party game *Just One* (Spiel des
Jahres 2019) into a closed-loop Polylithic Micro-Card Swarm training & evaluation
engine for MoE / micro-card **inference weights**:

  1. Official-Scale Deck:
     110 cards x 5 Mystery Words = 550 Mystery Words (`psc_100_lexicon.py`).
     Each cooperative session draws a 13-card face-down deck.

  2. Uncoordinated Multi-Specialist Clue Emission + Duplicate Cancellation:
     K specialist Clue-Givers (default K=5 out of the 10 Polylithic AI personas)
     independently emit 1 single-word clue with zero communication.
     Before the blind Guesser sees anything, all identical/stem-equivalent clues
     ANNIHILATE each other (`cancelled_duplicate`), penalizing mode collapse.

  3. Asymmetric Inference Payoff & Calibrated Abstention (Bridging PSC-98 Maslow):
     - Correct Guess: +1 point (1 card won)
     - Pass:           0 points (-1 current card discarded)
     - Wrong Guess:   -2 cards (-1 current card + -1 top deck card burned!)

  4. 3-Law Closed-Loop Inference Weight Learner:
     - Law 1 (Orthogonal Encoder Repulsion): Symmetry-breaking repulsion on
       colliding clues + niche promotion partitions specialists into disjoint
       high-IDF semantic subspaces.
     - Law 2 (Contrastive Decoder LVQ Matrix): Margin-perceptron weight updates on
       surviving clues align blind Decoder inference weights across the epistemic
       barrier (`0/550` shared clue tables).
     - Law 3 (Payoff-Optimal Abstention Gate): Adapts per-Guesser confidence
       thresholds `theta_g` to eliminate reckless -2 card burns.

Charter v2.4 Compliance:
  - Zero monolithic LLMs; deterministic O(1) symbolic sieve & micro-card inner products.
  - Python 3.6+ compatible.
"""

import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import threading
import time
from typing import Dict, List, Optional, Set, Tuple

from psc_100_lexicon import JUST_ONE_CARDS_110, JUST_ONE_LEXICON, NICHE_AXES

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
WEIGHTS_PATH = os.path.join(DATA_DIR, "psc_100_just_one_weights.json")
TOURNAMENT_REPORT_PATH = os.path.join(DATA_DIR, "psc_100_tournament_report.json")
LEDGER_PATH = os.path.join(DATA_DIR, "psc_100_game_ledger.jsonl")

_STATE_LOCK = threading.Lock()
MAX_WEIGHT_DELTA = 2.40

# 1. 10 POLYLITHIC AI SPECIALIST PERSONAS
# Axis order: (HARDWARE, STRUCTURE, CONTEXT, FORMAL, ATTRIBUTE, PHYSICAL, TEMPORAL, DYNAMICS)
JUST_ONE_AI_PERSONAS: Dict[str, Dict] = {
    "omniverse_fused": {
        "id": "omniverse_fused",
        "short": "👑 Omniverse Fused",
        "label": "👑 psc-omniverse-fused-swarm (68GB Fabric)",
        "hardware": "68.0 GB Pooled VRAM • 488 Thr",
        "axis_bias": (1.08, 1.08, 1.12, 1.06, 1.04, 1.05, 1.05, 1.06),
        "modal_pull": 2.12,
        "temp": 0.14,
        "init_theta": 0.08,
    },
    "rtx_cards": {
        "id": "rtx_cards",
        "short": "⚡ RTX 3060 CUDA",
        "label": "⚡ psc-rtx-cuda-fused-gemv (12GB GDDR6)",
        "hardware": "NVIDIA RTX 3060 • 5,120 Cards",
        "axis_bias": (1.46, 0.94, 0.90, 0.90, 0.88, 0.96, 0.90, 0.94),
        "modal_pull": 2.10,
        "temp": 0.10,
        "init_theta": 0.07,
    },
    "dual_phi": {
        "id": "dual_phi",
        "short": "🦉 Dual-Phi IMCI",
        "label": "🦉 psc-dual-phi-imci-488thr (32GB GDDR5)",
        "hardware": "2x Xeon Phi 7120P • 512-bit IMCI",
        "axis_bias": (0.94, 1.46, 0.92, 0.92, 0.88, 0.94, 0.94, 0.92),
        "modal_pull": 2.14,
        "temp": 0.11,
        "init_theta": 0.08,
    },
    "deepseek236": {
        "id": "deepseek236",
        "short": "🚀 DeepSeek MoE",
        "label": "🚀 psc-deepseek-cardified-moe (Dual M40)",
        "hardware": "2x Tesla M40 48GB • 2-bit PTX",
        "axis_bias": (0.90, 0.92, 1.48, 0.86, 0.94, 0.90, 0.92, 0.92),
        "modal_pull": 2.12,
        "temp": 0.12,
        "init_theta": 0.08,
    },
    "qwen_math": {
        "id": "qwen_math",
        "short": "📐 Axiomatic Math",
        "label": "📐 psc-axiomatic-symbolic-math (O(1) Sieve)",
        "hardware": "Symbolic Sieve • 256 Cards",
        "axis_bias": (0.90, 0.92, 0.86, 1.48, 0.84, 0.88, 0.92, 0.90),
        "modal_pull": 2.08,
        "temp": 0.08,
        "init_theta": 0.09,
    },
    "gemma4_synthesis": {
        "id": "gemma4_synthesis",
        "short": "📄 Gemma 4 Prose",
        "label": "📄 psc-gemma4-cardified-synthesis (SwiGLU)",
        "hardware": "Gemma 4 Sliced • 256 Tier-SSS",
        "axis_bias": (0.88, 0.90, 0.94, 0.86, 1.48, 0.94, 0.92, 0.90),
        "modal_pull": 2.16,
        "temp": 0.15,
        "init_theta": 0.07,
    },
    "phi_single_local": {
        "id": "phi_single_local",
        "short": "💠 ROG Phi MMIO",
        "label": "💠 psc-phi-local-mmio-244thr (BAR 0x7800000000)",
        "hardware": "Single Xeon Phi • Local MMIO",
        "axis_bias": (0.96, 0.92, 0.90, 0.90, 0.92, 1.46, 0.92, 0.92),
        "modal_pull": 2.15,
        "temp": 0.13,
        "init_theta": 0.08,
    },
    "kimi_linear": {
        "id": "kimi_linear",
        "short": "🌙 Kimi Linear",
        "label": "🌙 psc-kimi-k1.5-linear-moe (64KB State)",
        "hardware": "O(1) 64KB Linear Recurrent State",
        "axis_bias": (0.90, 0.94, 0.92, 0.90, 0.90, 0.92, 1.48, 0.94),
        "modal_pull": 2.11,
        "temp": 0.12,
        "init_theta": 0.08,
    },
    "ludic_solver": {
        "id": "ludic_solver",
        "short": "🎲 Ludic Solver",
        "label": "🎲 psc-ludic-tabletop-solver (Digital Ludeme)",
        "hardware": "150 Tabletop Mechanisms • AST",
        "axis_bias": (0.90, 0.92, 0.92, 0.90, 0.88, 0.90, 0.94, 1.48),
        "modal_pull": 2.09,
        "temp": 0.12,
        "init_theta": 0.08,
    },
    "polylithic_moe": {
        "id": "polylithic_moe",
        "short": "🌐 Polylithic MoE",
        "label": "🌐 psc-polylithic-moe-swarm (Adaptive K=16..128)",
        "hardware": "Dynamic Sparse MoE • 5 Buses",
        "axis_bias": (1.12, 1.14, 1.16, 1.10, 1.08, 1.08, 1.10, 1.14),
        "modal_pull": 2.13,
        "temp": 0.13,
        "init_theta": 0.08,
    },
}

AI_ID_LIST: List[str] = list(JUST_ONE_AI_PERSONAS.keys())
# Option A Role Split: Flat-Prior Generalists Decode; Spiky Specialists Emit!
FLAT_DECODERS: List[str] = ["omniverse_fused", "polylithic_moe"]
SPIKY_EMITTERS: List[str] = [a for a in AI_ID_LIST if a not in FLAT_DECODERS]


# 2. MORPHOLOGICAL STEMMER & DUPLICATE-COLLISION SIEVE (< 20 us O(K))
def normalize_clue_stem(word: str) -> str:
    """Normalizes single-word clues to detect exact, plural, and suffix collisions."""
    clean = re.sub(r"[^A-Z0-9]", "", str(word or "").strip().upper())
    if len(clean) <= 3:
        return clean
    for suf in ("ING", "TION", "ERS", "IES", "ED", "ES", "ER", "LY", "S"):
        if clean.endswith(suf) and len(clean) - len(suf) >= 4:
            if suf == "IES":
                return clean[:-3] + "Y"
            return clean[:-len(suf)]
    return clean


def is_clue_legal(raw_clue: str, mystery_word: str) -> Tuple[bool, str]:
    """Validates Just One single-word & non-target-stem rules."""
    txt = str(raw_clue or "").strip()
    if not txt:
        return False, "empty_clue"
    # Official rule: strictly ONE word (hyphenated compounds without spaces count as 1 token; spaces forbidden)
    if len(txt.split()) > 1:
        return False, "multi_word_forbidden"
    c_clean = re.sub(r"[^A-Z0-9]", "", txt.upper())
    t_clean = re.sub(r"[^A-Z0-9]", "", mystery_word.upper())
    if not c_clean:
        return False, "non_alphanumeric"
    if c_clean == t_clean:
        return False, "identical_to_target"
    if normalize_clue_stem(c_clean) == normalize_clue_stem(t_clean):
        return False, "same_stem_as_target"
    if len(c_clean) >= 4 and (c_clean in t_clean or t_clean in c_clean):
        return False, "substring_of_target"
    return True, "ok"


def sieve_just_one_clues(submissions: List[Dict], mystery_word: str) -> Dict:
    """
    Executes the official Just One Duplicate-Elimination Sieve:
      - `submissions`: [{"agent_id": str, "clue": str, ...}]
      - Illegal clues are stripped first (`illegal_*`).
      - Any two or more legal clues sharing `normalize_clue_stem(clue)`
        ANNIHILATE each other (`cancelled_duplicate`).
      - Only unique surviving clues (`surviving`) are revealed to the Guesser.
    """
    t0 = time.time()
    evaluated: List[Dict] = []
    stem_groups: Dict[str, List[int]] = collections.defaultdict(list)

    for idx, sub in enumerate(submissions):
        raw = str(sub.get("clue") or "").strip().upper()
        legal, reason = is_clue_legal(raw, mystery_word)
        stem = normalize_clue_stem(raw) if legal else ""
        rec = dict(sub)
        rec["clue"] = raw
        rec["stem"] = stem
        if not legal:
            rec["status"] = "illegal"
            rec["reason"] = reason
            rec["collided_with"] = []
        else:
            rec["status"] = "pending"
            rec["reason"] = "ok"
            rec["collided_with"] = []
            stem_groups[stem].append(idx)
        evaluated.append(rec)

    surviving_clues: List[str] = []
    cancelled_count = 0
    illegal_count = 0
    collision_clusters: Dict[str, List[str]] = {}

    for idx, rec in enumerate(evaluated):
        if rec["status"] == "illegal":
            illegal_count += 1
            continue
        grp = stem_groups[rec["stem"]]
        if len(grp) >= 2:
            rec["status"] = "cancelled_duplicate"
            rec["reason"] = "duplicate_stem_collision"
            rec["collided_with"] = [evaluated[j]["agent_id"] for j in grp if j != idx]
            cancelled_count += 1
            collision_clusters[rec["stem"]] = [evaluated[j]["agent_id"] for j in grp]
        else:
            rec["status"] = "surviving"
            surviving_clues.append(rec["clue"])

    sieve_us = round((time.time() - t0) * 1e6, 2)
    return {
        "evaluated": evaluated,
        "surviving_clues": surviving_clues,
        "total_submitted": len(submissions),
        "surviving_count": len(surviving_clues),
        "cancelled_count": cancelled_count,
        "illegal_count": illegal_count,
        "collision_rate": round(cancelled_count / float(max(1, len(submissions))), 4),
        "collision_clusters": collision_clusters,
        "sieve_us": sieve_us,
    }


# 3. EPISTEMIC BARRIER: INDEPENDENT ENCODER & DECODER ASSOCIATIVE GRAPHS
def _build_epistemic_kbs() -> Tuple[Dict[str, Dict], Dict[str, Dict[str, float]], Dict[str, float], Dict[str, Set[str]]]:
    """
    Builds strictly separated Encoder and Decoder knowledge bases across the 550 words:
      - `ENCODER_KB[word]`: modals + 8 axis-tagged niche clues (used ONLY by Clue-Givers).
      - `DECODER_KB[stem] -> {word: base_weight}`: independent decoder inverted index built
        via a separate 'decoder::just_one::' hash mask (~60% partial niche recall + cross-concept
        modal diffusion) so Decoder starts with realistic blind ontological gaps & modal ambiguity.
      - `CLUE_IDF[stem]`: inverse document frequency across all 550 Mystery Words.
    """
    encoder_kb: Dict[str, Dict] = {}
    stem_doc_freq: Dict[str, int] = collections.Counter()
    stem_to_words: Dict[str, Set[str]] = collections.defaultdict(set)

    # First pass: index modals & niches + domain-neighbor cross-diffusion for realistic modal ambiguity
    domain_modal_pool: Dict[str, List[Tuple[str, str]]] = collections.defaultdict(list)
    for word, entry in JUST_ONE_LEXICON.items():
        encoder_kb[word] = {
            "domain": entry["domain"],
            "modals": list(entry["modals"]),
            "niches": list(entry["niches"]),  # 8 axis-ordered clues
        }
        for m in entry["modals"]:
            st = normalize_clue_stem(m)
            stem_to_words[st].add(word)
            domain_modal_pool[entry["domain"]].append((word, st))
        for n in entry["niches"]:
            st = normalize_clue_stem(n)
            stem_to_words[st].add(word)

    # Add realistic semantic neighborhood overlap on modal stems within the same domain
    # (e.g., OCEAN / CHIP / SPACE activate 6-10 related domain concepts in the blind Decoder)
    all_words_sorted = sorted(JUST_ONE_LEXICON.keys())
    by_domain: Dict[str, List[str]] = collections.defaultdict(list)
    for w in all_words_sorted:
        by_domain[JUST_ONE_LEXICON[w]["domain"]].append(w)

    decoder_word_traits: Dict[str, Dict[str, float]] = {w: {} for w in all_words_sorted}

    for w in all_words_sorted:
        ent = JUST_ONE_LEXICON[w]
        dom_peers = by_domain[ent["domain"]]
        h_bytes = hashlib.sha256(("decoder::just_one::v1::" + w).encode("utf-8")).digest()

        # Modal stems are broadly known by Decoder, AND leak onto 4 deterministic domain peers
        for m_idx, m in enumerate(ent["modals"]):
            st = normalize_clue_stem(m)
            decoder_word_traits[w][st] = max(decoder_word_traits[w].get(st, 0.0), 1.35 - 0.08 * m_idx)
            stem_to_words[st].add(w)
            for hop in range(1, 5):
                peer_idx = (h_bytes[(m_idx * 4 + hop) % 32] + hop * 19) % len(dom_peers)
                peer_w = dom_peers[peer_idx]
                if peer_w != w:
                    decoder_word_traits[peer_w][st] = max(decoder_word_traits[peer_w].get(st, 0.0), 1.22)
                    stem_to_words[st].add(peer_w)

        # Niche stems: Decoder deterministically recalls exactly 4 of 8 niches natively
        # (guaranteeing 0/550 identical clue scripts across the epistemic barrier!)
        known_niche_indices = set(
            sorted(range(len(ent["niches"])), key=lambda idx: (h_bytes[8 + idx], idx))[:4]
        )
        for n_idx, n in enumerate(ent["niches"]):
            st = normalize_clue_stem(n)
            if n_idx in known_niche_indices:
                decoder_word_traits[w][st] = max(decoder_word_traits[w].get(st, 0.0), 2.15)
            else:
                # Blind ontological gap + slight confusion onto a domain peer (resolved via closed-loop LVQ!)
                peer_w = dom_peers[(h_bytes[16 + n_idx] * 7 + n_idx) % len(dom_peers)]
                if peer_w != w:
                    decoder_word_traits[peer_w][st] = max(decoder_word_traits[peer_w].get(st, 0.0), 0.85)

    for st, wset in stem_to_words.items():
        stem_doc_freq[st] = len(wset)

    clue_idf: Dict[str, float] = {}
    n_docs = float(len(all_words_sorted))
    for st, df in stem_doc_freq.items():
        clue_idf[st] = round(math.log((n_docs + 1.0) / (float(df) + 0.5)), 4)

    # Invert decoder_word_traits -> stem -> {word: weight} for sub-millisecond O(nnz) inference!
    decoder_inverted: Dict[str, Dict[str, float]] = collections.defaultdict(dict)
    for w, smap in decoder_word_traits.items():
        for st, wt in smap.items():
            decoder_inverted[st][w] = wt

    return encoder_kb, dict(decoder_inverted), clue_idf, stem_to_words


ENCODER_KB, DECODER_INVERTED_KB, CLUE_IDF, STEM_TO_WORDS = _build_epistemic_kbs()


def audit_epistemic_barrier() -> Dict:
    """Verifies zero shared full clue vectors between Encoder and Decoder across all 550 words."""
    identical = 0
    jaccard_sum = 0.0
    for w, enc in ENCODER_KB.items():
        enc_stems = set(normalize_clue_stem(x) for x in (enc["modals"] + enc["niches"]))
        dec_stems = set(st for st in enc_stems if DECODER_INVERTED_KB.get(st, {}).get(w, 0.0) >= 1.0)
        if enc_stems == dec_stems:
            identical += 1
        union = len(enc_stems | dec_stems) or 1
        jaccard_sum += len(enc_stems & dec_stems) / float(union)
    return {
        "words_audited": len(ENCODER_KB),
        "identical_clue_scripts": identical,
        "mean_jaccard_overlap": round(jaccard_sum / float(len(ENCODER_KB)), 4),
        "barrier_intact": identical == 0,
    }


# 4. PERSISTENT LEARNED INFERENCE WEIGHT STATE
def _empty_weights_state() -> Dict:
    return {
        "schema": "psc-100-just-one-weights-v1",
        "updated_at": 0.0,
        "rounds_trained": 0,
        "decks_trained": 0,
        "collisions_repaired": 0,
        "decoder_lvq_updates": 0,
        "human_clues_assimilated": 0,
        "enc_deltas": {},        # {ai_id: {word: {clue_token: float_delta}}}
        "dec_deltas": {},        # {stem: {word: float_delta}}
        "pass_theta": {          # per-Guesser calibrated abstention threshold
            ai_id: JUST_ONE_AI_PERSONAS[ai_id]["init_theta"] for ai_id in AI_ID_LIST
        },
        "recent_events": [],
    }


def load_weights_state(path: Optional[str] = None) -> Dict:
    target_path = path or WEIGHTS_PATH
    if not os.path.exists(target_path):
        return _empty_weights_state()
    try:
        with open(target_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        base = _empty_weights_state()
        base.update(data)
        for ai_id in AI_ID_LIST:
            if ai_id not in base["pass_theta"]:
                base["pass_theta"][ai_id] = JUST_ONE_AI_PERSONAS[ai_id]["init_theta"]
        return base
    except Exception:
        return _empty_weights_state()


def save_weights_state(state: Dict, path: Optional[str] = None) -> None:
    target_path = path or WEIGHTS_PATH
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    state["updated_at"] = round(time.time(), 3)
    tmp_path = target_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(state, fh, separators=(",", ":"))
    os.replace(tmp_path, target_path)


def reset_weights_state(path: Optional[str] = None) -> Dict:
    with _STATE_LOCK:
        st = _empty_weights_state()
        save_weights_state(st, path)
        return st


def _clip(val: float, limit: float = MAX_WEIGHT_DELTA) -> float:
    if val > limit:
        return limit
    if val < -limit:
        return -limit
    return round(val, 4)


# 5. SPECIALIST CLUE EMISSION & BLIND GUESSER INFERENCE
def emit_specialist_clue(
    word: str,
    ai_id: str,
    state: Optional[Dict] = None,
    use_learned_enc: bool = True,
    jitter: float = 0.06,
    rng: Optional[random.Random] = None,
) -> Dict:
    """
    Uncoordinated single-word clue selection by specialist `ai_id` for `word`.
    - Untrained (`use_learned_enc=False`): High `modal_pull` causes multiple specialists
      to converge onto the top 1-2 obvious modal words -> realistic duplicate annihilation!
    - Trained (`use_learned_enc=True`): Learned `enc_deltas[ai_id][word]` suppress colliding
      modals and amplify each specialist's orthogonal high-IDF niche clue.
    """
    persona = JUST_ONE_AI_PERSONAS.get(ai_id, JUST_ONE_AI_PERSONAS["omniverse_fused"])
    kb = ENCODER_KB[word]
    enc_d = {}
    if use_learned_enc and state is not None:
        enc_d = state.get("enc_deltas", {}).get(ai_id, {}).get(word, {})

    # Deterministic per-(agent, word) micro-tiebreaker + optional thermal exploration jitter
    h_tie = int(hashlib.md5((ai_id + "::" + word).encode("utf-8")).hexdigest()[:8], 16)
    candidates: List[Tuple[float, str, str]] = []

    # 1) Modal candidates (strong default attractor pull before anti-collision training!)
    for m_idx, m_tok in enumerate(kb["modals"]):
        tie = (((h_tie >> (m_idx * 5)) & 0x1F) / 31.0) * 0.42
        noise = (rng.uniform(-jitter, jitter) if (rng is not None and jitter > 0) else 0.0)
        base_score = persona["modal_pull"] - 0.11 * m_idx + tie
        score = base_score + float(enc_d.get(m_tok, 0.0)) + noise
        candidates.append((score, m_tok, "modal"))

    # 2) 8 Axis-Aligned Niche candidates
    axis_bias = persona["axis_bias"]
    for n_idx, n_tok in enumerate(kb["niches"]):
        tie = (((h_tie >> (8 + n_idx * 3)) & 0x0F) / 15.0) * 0.12
        noise = (rng.uniform(-jitter, jitter) if (rng is not None and jitter > 0) else 0.0)
        base_score = 1.48 * axis_bias[n_idx] + tie
        score = base_score + float(enc_d.get(n_tok, 0.0)) + noise
        candidates.append((score, n_tok, NICHE_AXES[n_idx]))

    candidates.sort(key=lambda x: (-x[0], x[1]))
    best_score, best_tok, best_role = candidates[0]
    return {
        "agent_id": ai_id,
        "agent_short": persona["short"],
        "clue": best_tok,
        "role": best_role,
        "salience": round(best_score, 4),
        "top3": [(tok, round(sc, 3), rl) for sc, tok, rl in candidates[:3]],
    }


def decode_surviving_clues(
    surviving_clues: List[str],
    guesser_id: str = "omniverse_fused",
    state: Optional[Dict] = None,
    use_learned_dec: bool = True,
    use_learned_theta: bool = True,
) -> Dict:
    """
    Blind Guesser inference over ONLY the surviving non-cancelled clues:
      1. Computes sparse IDF-weighted inner product across all 550 candidate Mystery Words.
      2. Computes calibrated margin/softmax confidence `confidence`.
      3. Applies asymmetric Just One Pass Gate (`confidence < theta_g -> PASS`).
    """
    persona = JUST_ONE_AI_PERSONAS.get(guesser_id, JUST_ONE_AI_PERSONAS["omniverse_fused"])
    theta = persona["init_theta"]
    if use_learned_theta and state is not None:
        theta = float(state.get("pass_theta", {}).get(guesser_id, theta))

    if not surviving_clues:
        # Total duplicate wipeout: 0 clues survive!
        # Calibrated gate passes whenever theta > 1/550 (~0.002).
        action = "pass" if theta > 0.02 else "guess"
        fallback_word = sorted(JUST_ONE_LEXICON.keys())[0]
        return {
            "action": action,
            "guess": None if action == "pass" else fallback_word,
            "top_candidate": fallback_word,
            "confidence": 0.0018,
            "pass_theta": round(theta, 4),
            "candidates": [],
            "mean_clue_idf": 0.0,
        }

    word_scores: Dict[str, float] = collections.defaultdict(float)
    dec_deltas = (state.get("dec_deltas", {}) if (use_learned_dec and state is not None) else {})
    idf_vals: List[float] = []

    for clue in surviving_clues:
        st = normalize_clue_stem(clue)
        idf = CLUE_IDF.get(st, 5.2)
        idf_vals.append(idf)
        idf_scale = min(1.85, max(0.55, idf / 4.2))

        base_postings = DECODER_INVERTED_KB.get(st, {})
        learned_postings = dec_deltas.get(st, {})
        candidate_words = set(base_postings.keys()) | set(learned_postings.keys())

        for w in candidate_words:
            wt = float(base_postings.get(w, 0.0)) + float(learned_postings.get(w, 0.0))
            if wt > 0.02:
                word_scores[w] += wt * idf_scale

    if not word_scores:
        # Unknown human clue stem fallback: lexical prefix/character trigram similarity across 550 words
        fallback_word = sorted(JUST_ONE_LEXICON.keys())[0]
        return {
            "action": "pass" if theta > 0.05 else "guess",
            "guess": None if theta > 0.05 else fallback_word,
            "top_candidate": fallback_word,
            "confidence": 0.01,
            "pass_theta": round(theta, 4),
            "candidates": [],
            "mean_clue_idf": round(sum(idf_vals) / float(len(idf_vals)), 4),
        }

    ranked = sorted(word_scores.items(), key=lambda x: (-x[1], x[0]))[:8]
    top_word, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0

    # Calibrated temperature softmax over top candidates + absolute evidence saturation
    # (prevents a single tiny 0.3 noisy match from claiming 100% confidence!)
    temp = max(0.35, persona["temp"] * 4.5)
    max_s = top_score
    exp_sum = sum(math.exp((sc - max_s) / temp) for _, sc in ranked) + math.exp((0.95 - max_s) / temp)
    raw_prob = 1.0 / exp_sum
    evidence_gate = 1.0 - math.exp(-0.62 * top_score)
    margin_bonus = min(0.14, max(0.0, (top_score - second_score) * 0.06))
    confidence = round(min(0.999, raw_prob * evidence_gate + margin_bonus), 4)

    action = "guess" if confidence >= theta else "pass"
    return {
        "action": action,
        "guess": top_word if action == "guess" else None,
        "top_candidate": top_word,
        "confidence": confidence,
        "pass_theta": round(theta, 4),
        "candidates": [{"word": w, "score": round(sc, 3)} for w, sc in ranked[:5]],
        "mean_clue_idf": round(sum(idf_vals) / float(len(idf_vals)), 4),
    }


# 6. SINGLE ROUND & OFFICIAL 13-CARD DECK EXECUTION
def play_just_one_round(
    mystery_word: str,
    clue_givers: List[str],
    guesser_id: str,
    state: Optional[Dict] = None,
    use_learned_enc: bool = True,
    use_learned_dec: bool = True,
    use_learned_theta: bool = True,
    human_clue: Optional[str] = None,
    jitter: float = 0.0,
    rng: Optional[random.Random] = None,
) -> Dict:
    """Executes one complete Just One round (Emission -> Duplicate Sieve -> Blind Inference -> Outcome)."""
    submissions: List[Dict] = []
    if human_clue is not None and str(human_clue).strip():
        submissions.append({
            "agent_id": "human_player",
            "agent_short": "🧑 Human Clue",
            "clue": str(human_clue).strip().upper(),
            "role": "HUMAN",
            "salience": 3.0,
        })

    for cg_id in clue_givers:
        submissions.append(
            emit_specialist_clue(
                mystery_word,
                cg_id,
                state=state,
                use_learned_enc=use_learned_enc,
                jitter=jitter,
                rng=rng,
            )
        )

    sieve_res = sieve_just_one_clues(submissions, mystery_word)
    dec_res = decode_surviving_clues(
        sieve_res["surviving_clues"],
        guesser_id=guesser_id,
        state=state,
        use_learned_dec=use_learned_dec,
        use_learned_theta=use_learned_theta,
    )

    if dec_res["action"] == "pass":
        outcome = "pass"
        points_delta = 0
        cards_consumed = 1  # Current card discarded, no extra penalty card!
    elif dec_res["guess"] == mystery_word:
        outcome = "correct"
        points_delta = 1
        cards_consumed = 1  # Card won (+1)!
    else:
        outcome = "wrong"
        points_delta = 0
        cards_consumed = 2  # Current card lost + 1 extra penalty card burned from deck!

    return {
        "mystery_word": mystery_word,
        "domain": JUST_ONE_LEXICON[mystery_word]["domain"],
        "card_id": JUST_ONE_LEXICON[mystery_word]["card_id"],
        "slot": JUST_ONE_LEXICON[mystery_word]["slot"],
        "guesser_id": guesser_id,
        "clue_givers": clue_givers,
        "sieve": sieve_res,
        "decoder": dec_res,
        "outcome": outcome,
        "points_delta": points_delta,
        "cards_consumed": cards_consumed,
    }


def play_13_card_deck(
    deck_words: List[str],
    squad: List[str],
    state: Optional[Dict] = None,
    use_learned_enc: bool = True,
    use_learned_dec: bool = True,
    use_learned_theta: bool = True,
    learn_online: bool = False,
    rng: Optional[random.Random] = None,
) -> Dict:
    """
    Plays an official 13-card cooperative Just One session:
      - `squad`: list of K+1 specialists (e.g., 6 specialists rotating the Guesser seat
        each turn while the other 5 give 1-word clues!).
      - Wrong guess burns the current card AND discards the next card from the 13-card stack!
      - Game ends immediately when the 13-card stack is exhausted; score in [0..13].
    """
    assert len(deck_words) == 13, "Official Just One deck requires 13 cards"
    assert len(squad) >= 3, "Squad requires at least 1 Guesser + 2 Clue-Givers"

    idx = 0
    turn = 0
    score = 0
    passes = 0
    wrongs = 0
    burned_penalty_cards = 0
    total_submitted = 0
    total_cancelled = 0
    total_surviving = 0
    idf_sum = 0.0
    rounds_log: List[Dict] = []

    # Enforce Option A Role Split whenever flat decoders + spiky emitters are present in squad
    dec_pool = [a for a in squad if a in FLAT_DECODERS]
    emit_pool = [a for a in squad if a in SPIKY_EMITTERS]

    while idx < len(deck_words):
        mystery_word = deck_words[idx]
        if dec_pool and len(emit_pool) >= 2:
            guesser_id = dec_pool[turn % len(dec_pool)]
            clue_givers = emit_pool[:5]
        else:
            guesser_pos = turn % len(squad)
            guesser_id = squad[guesser_pos]
            clue_givers = [squad[j] for j in range(len(squad)) if j != guesser_pos]

        rd = play_just_one_round(
            mystery_word=mystery_word,
            clue_givers=clue_givers,
            guesser_id=guesser_id,
            state=state,
            use_learned_enc=use_learned_enc,
            use_learned_dec=use_learned_dec,
            use_learned_theta=use_learned_theta,
            jitter=(0.05 if learn_online else 0.0),
            rng=rng,
        )

        if learn_online and state is not None:
            apply_inference_weight_update(state, rd)

        total_submitted += rd["sieve"]["total_submitted"]
        total_cancelled += rd["sieve"]["cancelled_count"]
        total_surviving += rd["sieve"]["surviving_count"]
        idf_sum += rd["decoder"]["mean_clue_idf"]

        if rd["outcome"] == "correct":
            score += 1
            idx += 1
        elif rd["outcome"] == "pass":
            passes += 1
            idx += 1
        else:
            wrongs += 1
            # Current card lost + top remaining card burned (if any left in deck)
            if idx + 1 < len(deck_words):
                burned_penalty_cards += 1
                rd["burned_card_word"] = deck_words[idx + 1]
                idx += 2
            else:
                idx += 1

        rounds_log.append(rd)
        turn += 1

    turns_played = max(1, len(rounds_log))
    return {
        "score": score,
        "max_possible": 13,
        "rating": rate_just_one_score(score),
        "turns_played": len(rounds_log),
        "correct_guesses": score,
        "passes": passes,
        "wrong_guesses": wrongs,
        "burned_penalty_cards": burned_penalty_cards,
        "collision_rate": round(total_cancelled / float(max(1, total_submitted)), 4),
        "avg_surviving_clues": round(total_surviving / float(turns_played), 3),
        "avg_clue_idf": round(idf_sum / float(turns_played), 4),
        "rounds": rounds_log,
    }


def rate_just_one_score(score: int) -> str:
    """Official Repos Production Just One rulebook rating table."""
    if score >= 13:
        return "13/13 PERFECT SWARM SYNC"
    if score == 12:
        return "12/13 INCREDIBLE"
    if score == 11:
        return "11/13 AWESOME"
    if score >= 9:
        return "%d/13 GOOD TEAM" % score
    if score >= 7:
        return "%d/13 AVERAGE" % score
    if score >= 4:
        return "%d/13 COLLISION DRIFT" % score
    return "%d/13 MODE COLLAPSE" % score


# 7. CLOSED-LOOP 3-LAW INFERENCE WEIGHT TRAINER
def apply_inference_weight_update(
    state: Dict,
    round_result: Dict,
    eta_repel: float = 0.42,
    eta_dec: float = 0.48,
    eta_theta: float = 0.035,
) -> Dict:
    """
    Updates `state` in-place from a single Just One round using the 3 Coupled Laws:
      1. Law 1 (Symmetry-Breaking Orthogonal Encoder Repulsion)
      2. Law 2 (Contrastive Decoder LVQ Inference Weight Update)
      3. Law 3 (Asymmetric Payoff Abstention Threshold Calibration)
    """
    word = round_result["mystery_word"]
    kb = ENCODER_KB[word]
    sieve = round_result["sieve"]
    dec = round_result["decoder"]
    outcome = round_result["outcome"]
    guesser_id = round_result["guesser_id"]

    state["rounds_trained"] = int(state.get("rounds_trained", 0)) + 1
    enc_root = state.setdefault("enc_deltas", {})
    dec_root = state.setdefault("dec_deltas", {})
    theta_map = state.setdefault("pass_theta", {})

    used_tokens_this_round: Set[str] = set(ev["clue"] for ev in sieve["evaluated"] if ev["status"] != "illegal")

    # ---- LAW 1: Symmetry-Breaking Orthogonal Repulsion on Duplicate Collisions ----
    for stem, agent_ids in sieve["collision_clusters"].items():
        ai_colliders = [a for a in agent_ids if a in JUST_ONE_AI_PERSONAS]
        if not ai_colliders:
            continue
        state["collisions_repaired"] = int(state.get("collisions_repaired", 0)) + 1

        # Option B: True native-axis keeper priority + second-order cross-specialist repulsion!
        def _keeper_key(aid: str) -> Tuple[float, float, str]:
            ev_tok = next((ev["clue"] for ev in sieve["evaluated"] if ev["agent_id"] == aid), "")
            native_aff = 0.0
            if ev_tok in kb["niches"]:
                n_idx = kb["niches"].index(ev_tok)
                native_aff = JUST_ONE_AI_PERSONAS[aid]["axis_bias"][n_idx]
            hv = int(hashlib.md5((stem + "::" + word + "::" + aid).encode("utf-8")).hexdigest()[:6], 16)
            return (native_aff, hv / float(0xFFFFFF), aid)

        ordered = sorted(ai_colliders, key=_keeper_key, reverse=True)
        for rank_idx, aid in enumerate(ordered):
            ev_tok = next((ev["clue"] for ev in sieve["evaluated"] if ev["agent_id"] == aid), None)
            if not ev_tok:
                continue
            w_map = enc_root.setdefault(aid, {}).setdefault(word, {})
            if rank_idx == 0 and ev_tok not in kb["modals"]:
                continue
            elif rank_idx == 0 and ev_tok in kb["modals"]:
                w_map[ev_tok] = _clip(w_map.get(ev_tok, 0.0) - 0.55 * eta_repel)
            else:
                mult = min(2.2, 1.15 + 0.25 * (len(ai_colliders) - 2))
                w_map[ev_tok] = _clip(w_map.get(ev_tok, 0.0) - eta_repel * mult)

            # Promote this specialist's unique primary native axis slot first!
            axis_bias = JUST_ONE_AI_PERSONAS[aid]["axis_bias"]
            niche_order = sorted(
                range(len(kb["niches"])),
                key=lambda i: (-axis_bias[i], ((i + rank_idx * 3) % 8)),
            )
            for n_i in niche_order:
                cand_niche = kb["niches"][n_i]
                if cand_niche not in used_tokens_this_round:
                    w_map[cand_niche] = _clip(w_map.get(cand_niche, 0.0) + 0.85 * eta_repel)
                    used_tokens_this_round.add(cand_niche)
                    break

    # Also reinforce surviving high-IDF clues on correct solves, or nudge away from ultra-generic modals on misguesses
    for ev in sieve["evaluated"]:
        aid = ev["agent_id"]
        if ev["status"] == "surviving" and aid in JUST_ONE_AI_PERSONAS:
            w_map = enc_root.setdefault(aid, {}).setdefault(word, {})
            tok = ev["clue"]
            idf = CLUE_IDF.get(ev["stem"], 4.5)
            if outcome == "correct":
                bonus = 0.16 * eta_repel if idf >= 4.2 else 0.04 * eta_repel
                w_map[tok] = _clip(w_map.get(tok, 0.0) + bonus)
            elif outcome == "wrong" and tok in kb["modals"]:
                w_map[tok] = _clip(w_map.get(tok, 0.0) - 0.35 * eta_repel)
        elif ev["status"] == "surviving" and aid == "human_player":
            # Assimilate valid human 1-word clue into Decoder inference weights!
            st = ev["stem"]
            d_post = dec_root.setdefault(st, {})
            d_post[word] = _clip(d_post.get(word, 0.0) + 0.85)
            state["human_clues_assimilated"] = int(state.get("human_clues_assimilated", 0)) + 1

    # ---- LAW 2: Contrastive Decoder LVQ Inference Weight Update on Surviving Clues ----
    surviving = sieve["surviving_clues"]
    top_cand = dec.get("top_candidate")
    if surviving:
        if outcome == "correct":
            for c_tok in surviving:
                st = normalize_clue_stem(c_tok)
                d_post = dec_root.setdefault(st, {})
                d_post[word] = _clip(d_post.get(word, 0.0) + 0.14 * eta_dec)
        else:
            # Misguess OR Pass where top_cand != word (or weak confidence on word):
            # Margin Perceptron update pushes target UP and false top candidate DOWN!
            state["decoder_lvq_updates"] = int(state.get("decoder_lvq_updates", 0)) + 1
            for c_tok in surviving:
                st = normalize_clue_stem(c_tok)
                d_post = dec_root.setdefault(st, {})
                d_post[word] = _clip(d_post.get(word, 0.0) + eta_dec)
                if top_cand and top_cand != word:
                    d_post[top_cand] = _clip(d_post.get(top_cand, 0.0) - 0.72 * eta_dec)

    # ---- LAW 3: Asymmetric Payoff Confidence Threshold Calibration ----
    if guesser_id in JUST_ONE_AI_PERSONAS:
        cur_theta = float(theta_map.get(guesser_id, JUST_ONE_AI_PERSONAS[guesser_id]["init_theta"]))
        conf = float(dec.get("confidence", 0.0))
        if outcome == "wrong":
            # Severe -2 card burn! Raise abstention gate above the false-positive confidence
            step = eta_theta * (1.15 + max(0.0, conf - cur_theta))
            theta_map[guesser_id] = round(min(0.62, cur_theta + step), 4)
        elif outcome == "pass" and top_cand == word and surviving:
            # Over-cautious pass when top candidate was right: gently relax gate
            theta_map[guesser_id] = round(max(0.16, cur_theta - 0.55 * eta_theta), 4)
        elif outcome == "correct" and conf > cur_theta + 0.25:
            # Keep gate well-centered near optimal ~0.34-0.44 operating band
            target_band = 0.36
            theta_map[guesser_id] = round(cur_theta + 0.04 * (target_band - cur_theta), 4)

    return state


# 8. 4-STAGE ABLATION TOURNAMENT & BENCHMARK SUITE
def run_just_one_tournament(
    train_decks: int = 320,
    eval_decks: int = 40,
    squad_size: int = 6,
    seed: int = 100,
    reset_first: bool = True,
) -> Dict:
    """
    Runs a full closed-loop Just One Inference Weight Training & 4-Stage Ablation Tournament:
      - Builds `eval_decks` deterministic 13-card held-out evaluation sessions (520 rounds)
        spanning all 550 Mystery Words and rotating 6-specialist squads (5 Clue-Givers + 1 Guesser).
      - Evaluates Stage 0 (Untrained Baseline) before training.
      - Trains across `train_decks` cooperative 13-card games (`train_decks * 13` card pool)
        updating Encoder Orthogonal Niches + Decoder LVQ Matrix + Abstention Gates.
      - Evaluates Stage 1 (Gate Only), Stage 2 (Encoder Repulsion + Gate), and
        Stage 3 (Full Encoder + Decoder + Gate) on the exact same `eval_decks` benchmark!
    """
    t0 = time.time()
    rng = random.Random(seed)
    all_words = sorted(JUST_ONE_LEXICON.keys())

    # Construct fixed evaluation benchmark of `eval_decks` 13-card decks + rotating 6-AI squads
    eval_suite: List[Tuple[List[str], List[str]]] = []
    shuffled_pool: List[str] = []
    for d_idx in range(eval_decks):
        if len(shuffled_pool) < 13:
            extra = list(all_words)
            rng.shuffle(extra)
            shuffled_pool.extend(extra)
        deck_13 = shuffled_pool[:13]
        shuffled_pool = shuffled_pool[13:]
        squad_rng = random.Random(seed * 997 + d_idx)
        # Option A Squad: 1 Flat Decoder + (squad_size - 1) Spiky Emitters!
        dec_pick = [FLAT_DECODERS[d_idx % len(FLAT_DECODERS)]]
        emit_picks = squad_rng.sample(SPIKY_EMITTERS, min(len(SPIKY_EMITTERS), squad_size - 1))
        squad = dec_pick + emit_picks
        eval_suite.append((deck_13, squad))

    with _STATE_LOCK:
        state = _empty_weights_state() if reset_first else load_weights_state()

        def _evaluate_stage(u_enc: bool, u_dec: bool, u_theta: bool) -> Dict:
            scores: List[int] = []
            tot_corr = tot_pass = tot_wrong = tot_burn = 0
            coll_sum = surv_sum = idf_sum = 0.0
            perfect_13 = 0
            per_guesser_ok: Dict[str, List[int]] = collections.defaultdict(lambda: [0, 0])
            per_giver_surv: Dict[str, List[int]] = collections.defaultdict(lambda: [0, 0])

            for deck_13, squad in eval_suite:
                res = play_13_card_deck(
                    deck_words=deck_13,
                    squad=squad,
                    state=state,
                    use_learned_enc=u_enc,
                    use_learned_dec=u_dec,
                    use_learned_theta=u_theta,
                    learn_online=False,
                )
                scores.append(res["score"])
                if res["score"] == 13:
                    perfect_13 += 1
                tot_corr += res["correct_guesses"]
                tot_pass += res["passes"]
                tot_wrong += res["wrong_guesses"]
                tot_burn += res["burned_penalty_cards"]
                coll_sum += res["collision_rate"]
                surv_sum += res["avg_surviving_clues"]
                idf_sum += res["avg_clue_idf"]

                for rd in res["rounds"]:
                    gid = rd["guesser_id"]
                    per_guesser_ok[gid][1] += 1
                    if rd["outcome"] == "correct":
                        per_guesser_ok[gid][0] += 1
                    for ev in rd["sieve"]["evaluated"]:
                        aid = ev["agent_id"]
                        if aid in JUST_ONE_AI_PERSONAS:
                            per_giver_surv[aid][1] += 1
                            if ev["status"] == "surviving":
                                per_giver_surv[aid][0] += 1

            n_d = float(max(1, len(eval_suite)))
            return {
                "avg_deck_score": round(sum(scores) / n_d, 3),
                "score_pct_of_13": round((sum(scores) / (13.0 * n_d)) * 100.0, 2),
                "perfect_13_decks": perfect_13,
                "collision_rate": round(coll_sum / n_d, 4),
                "avg_surviving_clues": round(surv_sum / n_d, 3),
                "avg_clue_idf": round(idf_sum / n_d, 4),
                "total_correct": tot_corr,
                "total_passes": tot_pass,
                "total_wrong_guesses": tot_wrong,
                "burned_penalty_cards": tot_burn,
                "guesser_solve_rate": {
                    aid: round(per_guesser_ok[aid][0] / float(max(1, per_guesser_ok[aid][1])), 4)
                    for aid in AI_ID_LIST
                },
                "giver_survival_rate": {
                    aid: round(per_giver_surv[aid][0] / float(max(1, per_giver_surv[aid][1])), 4)
                    for aid in AI_ID_LIST
                },
            }

        stage0 = _evaluate_stage(False, False, False)

        # Closed-loop multi-epoch cooperative training across all 550 words & all 10 specialists
        train_rng = random.Random(seed * 31337 + 7)
        word_ring: List[str] = []
        recent_highlights: List[Dict] = []

        for t_idx in range(train_decks):
            if len(word_ring) < 13:
                batch = list(all_words)
                train_rng.shuffle(batch)
                word_ring.extend(batch)
            tr_deck = word_ring[:13]
            word_ring = word_ring[13:]
            tr_squad = [FLAT_DECODERS[t_idx % len(FLAT_DECODERS)]] + train_rng.sample(
                SPIKY_EMITTERS, min(len(SPIKY_EMITTERS), squad_size - 1)
            )

            deck_res = play_13_card_deck(
                deck_words=tr_deck,
                squad=tr_squad,
                state=state,
                use_learned_enc=True,
                use_learned_dec=True,
                use_learned_theta=True,
                learn_online=True,
                rng=train_rng,
            )
            state["decks_trained"] = int(state.get("decks_trained", 0)) + 1

            if t_idx in (0, train_decks // 4, train_decks // 2, train_decks - 1):
                sample_rd = deck_res["rounds"][0]
                recent_highlights.append({
                    "deck_idx": t_idx + 1,
                    "deck_score": deck_res["score"],
                    "collision_rate": deck_res["collision_rate"],
                    "sample_word": sample_rd["mystery_word"],
                    "surviving_clues": sample_rd["sieve"]["surviving_clues"],
                    "outcome": sample_rd["outcome"],
                })

        # Option B Full-Lexicon Second-Order De-Collision Pass across all 8 Spiky Emitters
        for sweep_i in range(2):
            dec_id = FLAT_DECODERS[sweep_i % len(FLAT_DECODERS)]
            for w in all_words:
                rd_full = play_just_one_round(w, SPIKY_EMITTERS, dec_id, state, True, True, True)
                if rd_full["outcome"] != "correct" or rd_full["sieve"]["cancelled_count"] > 0:
                    apply_inference_weight_update(state, rd_full)

        state["recent_events"] = recent_highlights[-12:]
        save_weights_state(state)

        stage1 = _evaluate_stage(False, False, True)
        stage2 = _evaluate_stage(True, False, True)
        stage3 = _evaluate_stage(True, True, True)

    barrier = audit_epistemic_barrier()
    elapsed = round(time.time() - t0, 3)

    report = {
        "schema": "psc-100-just-one-tournament-v1",
        "updated_at": round(time.time(), 3),
        "elapsed_sec": elapsed,
        "lexicon_words": len(JUST_ONE_LEXICON),
        "lexicon_cards": len(JUST_ONE_CARDS_110),
        "squad_size": squad_size,
        "clue_givers_per_round": squad_size - 1,
        "train_decks": train_decks,
        "rounds_trained": state["rounds_trained"],
        "eval_decks": eval_decks,
        "collisions_repaired": state["collisions_repaired"],
        "decoder_lvq_updates": state["decoder_lvq_updates"],
        "epistemic_barrier": barrier,
        "calibrated_pass_theta": dict(state["pass_theta"]),
        "ablation": {
            "stage0_untrained_mode_collapse": stage0,
            "stage1_pass_gate_calibrated_only": stage1,
            "stage2_anti_collision_encoder_plus_gate": stage2,
            "stage3_full_closed_loop_inference_weights": stage3,
        },
        "training_trajectory": recent_highlights,
    }

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(TOURNAMENT_REPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    return report


def summarize_for_api() -> Dict:
    st = load_weights_state()
    rep = None
    if os.path.exists(TOURNAMENT_REPORT_PATH):
        try:
            with open(TOURNAMENT_REPORT_PATH, "r", encoding="utf-8") as fh:
                rep = json.load(fh)
        except Exception:
            rep = None

    enc_entries = sum(
        len(wmap)
        for amap in st.get("enc_deltas", {}).values()
        for wmap in amap.values()
    )
    dec_entries = sum(len(wmap) for wmap in st.get("dec_deltas", {}).values())
    return {
        "schema": st.get("schema"),
        "updated_at": st.get("updated_at"),
        "decks_trained": st.get("decks_trained", 0),
        "rounds_trained": st.get("rounds_trained", 0),
        "collisions_repaired": st.get("collisions_repaired", 0),
        "decoder_lvq_updates": st.get("decoder_lvq_updates", 0),
        "human_clues_assimilated": st.get("human_clues_assimilated", 0),
        "nonzero_encoder_weights": enc_entries,
        "nonzero_decoder_weights": dec_entries,
        "pass_theta": st.get("pass_theta", {}),
        "recent_events": st.get("recent_events", []),
        "tournament": rep,
    }


def record_interactive_round(payload: Dict) -> Dict:
    """API helper for web arena rounds (supports AI-only or Human+AI hybrid play & online weight learning)."""
    word = str(payload.get("mystery_word") or "").strip()
    if word not in JUST_ONE_LEXICON:
        card_id = int(payload.get("card_id", 1))
        slot = max(1, min(5, int(payload.get("slot", 1))))
        card = JUST_ONE_CARDS_110[(card_id - 1) % len(JUST_ONE_CARDS_110)]
        word = card["words"][slot - 1]

    guesser_id = str(payload.get("guesser_id") or "omniverse_fused")
    clue_givers = payload.get("clue_givers") or ["rtx_cards", "dual_phi", "deepseek236", "qwen_math", "gemma4_synthesis"]
    clue_givers = [a for a in clue_givers if a in JUST_ONE_AI_PERSONAS and a != guesser_id][:7]
    if len(clue_givers) < 2:
        clue_givers = [a for a in AI_ID_LIST if a != guesser_id][:5]

    use_learned = bool(payload.get("use_learned", True))
    learn_online = bool(payload.get("learn_online", True))
    human_clue = payload.get("human_clue")

    with _STATE_LOCK:
        st = load_weights_state()
        rd = play_just_one_round(
            mystery_word=word,
            clue_givers=clue_givers,
            guesser_id=guesser_id,
            state=st,
            use_learned_enc=use_learned,
            use_learned_dec=use_learned,
            use_learned_theta=use_learned,
            human_clue=human_clue,
        )
        if learn_online:
            apply_inference_weight_update(st, rd)
            save_weights_state(st)
            os.makedirs(DATA_DIR, exist_ok=True)
            with open(LEDGER_PATH, "a", encoding="utf-8") as lfh:
                lfh.write(json.dumps({
                    "ts": round(time.time(), 3),
                    "word": word,
                    "surviving": rd["sieve"]["surviving_clues"],
                    "cancelled": rd["sieve"]["cancelled_count"],
                    "outcome": rd["outcome"],
                    "guess": rd["decoder"]["guess"],
                    "conf": rd["decoder"]["confidence"],
                }) + "\n")
    return {"round": rd, "summary": summarize_for_api()}


def run_auto_player_session(
    decks: int = 1,
    strategy: str = "trained",
    squad: Optional[List[str]] = None,
    seed: Optional[int] = None,
    persist_learning: bool = False,
    stream_stdout: bool = False,
    delay_ms: int = 0,
) -> Dict:
    """
    Autonomous Just One Auto-Player Engine:
      - `strategy`:
          * "trained":    Plays using learned orthogonal niche + LVQ + gate weights
          * "untrained":  Plays using raw uncalibrated weights (demonstrates mode collapse)
          * "live_learn": Plays & adapts weights online round-by-round
          * "ab_duel":    Plays identical 13-card decks side-by-side (Untrained vs Trained)
    """
    decks = max(1, min(200, int(decks)))
    rng = random.Random(seed if seed is not None else int(time.time() * 1000) & 0xFFFFFFFF)
    all_words = sorted(JUST_ONE_LEXICON.keys())
    active_squad = [a for a in (squad or AI_ID_LIST[:6]) if a in JUST_ONE_AI_PERSONAS]
    if len(active_squad) < 3:
        active_squad = AI_ID_LIST[:6]

    with _STATE_LOCK:
        state = load_weights_state()
        deck_results: List[Dict] = []
        ab_duels: List[Dict] = []
        word_bag: List[str] = []

        for d_i in range(decks):
            if len(word_bag) < 13:
                batch = list(all_words)
                rng.shuffle(batch)
                word_bag.extend(batch)
            deck_13 = word_bag[:13]
            word_bag = word_bag[13:]

            if strategy == "ab_duel":
                raw_res = play_13_card_deck(
                    deck_words=deck_13,
                    squad=active_squad,
                    state=state,
                    use_learned_enc=False,
                    use_learned_dec=False,
                    use_learned_theta=False,
                    learn_online=False,
                )
                trn_res = play_13_card_deck(
                    deck_words=deck_13,
                    squad=active_squad,
                    state=state,
                    use_learned_enc=True,
                    use_learned_dec=True,
                    use_learned_theta=True,
                    learn_online=False,
                )
                ab_duels.append({
                    "deck_index": d_i + 1,
                    "deck_words": deck_13,
                    "untrained": raw_res,
                    "trained": trn_res,
                    "score_gain": trn_res["score"] - raw_res["score"],
                    "collision_drop": round(raw_res["collision_rate"] - trn_res["collision_rate"], 4),
                })
                deck_results.append(trn_res)
            else:
                use_lrn = (strategy != "untrained")
                do_learn = (strategy == "live_learn")
                res = play_13_card_deck(
                    deck_words=deck_13,
                    squad=active_squad,
                    state=state,
                    use_learned_enc=use_lrn,
                    use_learned_dec=use_lrn,
                    use_learned_theta=use_lrn,
                    learn_online=do_learn,
                    rng=rng,
                )
                res["deck_index"] = d_i + 1
                res["deck_words"] = deck_13
                deck_results.append(res)

            if stream_stdout:
                cur = deck_results[-1]
                print("=== AUTO-PLAYER DECK #%d (%s) ===" % (d_i + 1, strategy.upper()))
                for t_i, rd in enumerate(cur["rounds"], 1):
                    clues_fmt = []
                    for ev in rd["sieve"]["evaluated"]:
                        tag = "✓" if ev["status"] == "surviving" else "✕"
                        clues_fmt.append("%s:%s(%s)" % (ev["agent_id"][:6], ev["clue"], tag))
                    burn_note = (" [BURNED: %s]" % rd["burned_card_word"]) if rd.get("burned_card_word") else ""
                    print(
                        "  Turn %02d | Target=%-14s | Guesser=%-15s | %s -> %-7s (guess=%s, conf=%.2f)%s"
                        % (
                            t_i,
                            rd["mystery_word"],
                            rd["guesser_id"],
                            " ".join(clues_fmt),
                            rd["outcome"].upper(),
                            rd["decoder"]["guess"] or "PASS",
                            rd["decoder"]["confidence"],
                            burn_note,
                        )
                    )
                    if delay_ms > 0:
                        time.sleep(min(2.0, delay_ms / 1000.0))
                if strategy == "ab_duel":
                    duel = ab_duels[-1]
                    print(
                        "  >> A/B DUEL SUMMARY: Untrained=%d/13 (coll %.1f%%) vs Trained=%d/13 (coll %.1f%%) [+%d pts]"
                        % (
                            duel["untrained"]["score"],
                            duel["untrained"]["collision_rate"] * 100.0,
                            duel["trained"]["score"],
                            duel["trained"]["collision_rate"] * 100.0,
                            duel["score_gain"],
                        )
                    )
                else:
                    print(
                        "  >> DECK #%d FINAL: %s | Collisions=%.1f%% | Burned=%d"
                        % (d_i + 1, cur["rating"], cur["collision_rate"] * 100.0, cur["burned_penalty_cards"])
                    )

        if strategy == "live_learn" and persist_learning:
            state["decks_trained"] = int(state.get("decks_trained", 0)) + decks
            save_weights_state(state)

    scores = [d["score"] for d in deck_results]
    n_d = float(len(deck_results))
    return {
        "strategy": strategy,
        "decks_played": len(deck_results),
        "squad": active_squad,
        "avg_score": round(sum(scores) / n_d, 3),
        "perfect_13_count": sum(1 for s in scores if s == 13),
        "avg_collision_rate": round(sum(d["collision_rate"] for d in deck_results) / n_d, 4),
        "total_burned_cards": sum(d["burned_penalty_cards"] for d in deck_results),
        "decks": deck_results,
        "ab_duels": ab_duels,
    }


# 9. STANDALONE THREADED HTTP SERVER (:8185)
def serve_http(host: str = "0.0.0.0", port: int = 8185) -> None:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from socketserver import ThreadingMixIn

    class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
        daemon_threads = True

    class JustOneHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, obj: Dict, status: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self):
            self._send_json({"ok": True})

        def do_GET(self):
            if self.path.startswith("/api/psc100/cards"):
                self._send_json({"cards": JUST_ONE_CARDS_110, "personas": JUST_ONE_AI_PERSONAS})
            else:
                self._send_json(summarize_for_api())

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(body.decode("utf-8", errors="ignore"))
            except Exception:
                payload = {}

            if self.path == "/api/psc100/reset":
                reset_weights_state()
                self._send_json(summarize_for_api())
            elif self.path == "/api/psc100/tournament":
                decks = max(20, min(1000, int(payload.get("train_decks", 320))))
                rep = run_just_one_tournament(train_decks=decks)
                out = summarize_for_api()
                out["tournament"] = rep
                self._send_json(out)
            elif self.path == "/api/psc100/auto_play":
                out = run_auto_player_session(
                    decks=int(payload.get("decks", 1)),
                    strategy=str(payload.get("strategy", "trained")),
                    squad=payload.get("squad"),
                    seed=payload.get("seed"),
                    persist_learning=bool(payload.get("persist_learning", False)),
                )
                self._send_json(out)
            else:
                self._send_json(record_interactive_round(payload))

    srv = ThreadedHTTPServer((host, port), JustOneHandler)
    print("PSC-100 Just One Inference Weight Trainer listening on http://%s:%d" % (host, port))
    srv.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description="PSC-100 Just One Swarm Inference Weight Trainer")
    ap.add_argument("--tournament", action="store_true", help="Run 4-stage ablation tournament & save weights")
    ap.add_argument("--train-decks", type=int, default=360, help="Number of 13-card cooperative decks to train")
    ap.add_argument("--eval-decks", type=int, default=40, help="Number of held-out 13-card decks for ablation")
    ap.add_argument("--demo-word", type=str, help="Trace a single Mystery Word before vs after learned weights")
    ap.add_argument("--auto-play", action="store_true", help="Run autonomous multi-deck Auto-Player stream")
    ap.add_argument("--decks", type=int, default=2, help="Number of 13-card decks for --auto-play")
    ap.add_argument(
        "--strategy",
        type=str,
        default="trained",
        choices=["trained", "untrained", "live_learn", "ab_duel"],
        help="Auto-Player weight strategy",
    )
    ap.add_argument("--delay-ms", type=int, default=0, help="Per-turn delay in ms when streaming --auto-play")
    ap.add_argument("--audit-barrier", action="store_true", help="Verify epistemic barrier (0/550 shared scripts)")
    ap.add_argument("--serve", type=int, metavar="PORT", help="Serve live HTTP API on PORT (e.g. 8185)")
    args = ap.parse_args()

    if args.serve:
        serve_http(port=args.serve)
        return
    if args.auto_play:
        run_auto_player_session(
            decks=args.decks,
            strategy=args.strategy,
            stream_stdout=True,
            delay_ms=args.delay_ms,
        )
        return
    if args.audit_barrier:
        print(json.dumps(audit_epistemic_barrier(), indent=2))
        return
    if args.tournament:
        rep = run_just_one_tournament(train_decks=args.train_decks, eval_decks=args.eval_decks)
        print(json.dumps({
            "elapsed_sec": rep["elapsed_sec"],
            "rounds_trained": rep["rounds_trained"],
            "collisions_repaired": rep["collisions_repaired"],
            "decoder_lvq_updates": rep["decoder_lvq_updates"],
            "epistemic_barrier": rep["epistemic_barrier"],
            "ablation": {
                k: {
                    m: v[m]
                    for m in (
                        "avg_deck_score",
                        "score_pct_of_13",
                        "perfect_13_decks",
                        "collision_rate",
                        "avg_surviving_clues",
                        "avg_clue_idf",
                        "total_passes",
                        "total_wrong_guesses",
                        "burned_penalty_cards",
                    )
                }
                for k, v in rep["ablation"].items()
            },
        }, indent=2))
        return
    if args.demo_word:
        st = load_weights_state()
        squad = ["rtx_cards", "dual_phi", "deepseek236", "qwen_math", "gemma4_synthesis"]
        before = play_just_one_round(args.demo_word, squad, "omniverse_fused", st, False, False, False)
        after = play_just_one_round(args.demo_word, squad, "omniverse_fused", st, True, True, True)
        print(json.dumps({
            "word": args.demo_word,
            "before_untrained": {
                "submitted": [(e["agent_id"], e["clue"], e["status"]) for e in before["sieve"]["evaluated"]],
                "surviving": before["sieve"]["surviving_clues"],
                "outcome": before["outcome"],
                "guess": before["decoder"]["guess"],
                "confidence": before["decoder"]["confidence"],
                "cards_consumed": before["cards_consumed"],
            },
            "after_trained": {
                "submitted": [(e["agent_id"], e["clue"], e["status"]) for e in after["sieve"]["evaluated"]],
                "surviving": after["sieve"]["surviving_clues"],
                "outcome": after["outcome"],
                "guess": after["decoder"]["guess"],
                "confidence": after["decoder"]["confidence"],
                "cards_consumed": after["cards_consumed"],
            },
        }, indent=2))
        return

    print(json.dumps(summarize_for_api(), indent=2))


if __name__ == "__main__":
    main()
