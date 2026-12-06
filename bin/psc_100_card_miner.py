#!/usr/bin/env python3
"""
PSC-100 TLM Micro-Card Miner (2-Bit PHI1 Quantized Inference Weight Packager)

Compiles the learned PSC-100 *Just One* Orthogonal Encoder Niche Weights,
Contrastive Decoder LVQ Weights, and Calibrated Pass-Gate Thresholds across all
550 Mystery Words (110 cards x 5 words) into native 2-bit `PHI1` (`0x50484931` /
`1IHP`) quantized micro-card `.bin` shards in:
  1. `/mnt/fast_nvme/card_vault/ai_conversation_archive/psc_100_just_one_cards/`
  2. `data/psc_100_just_one_550_2bit.bin`
  3. `data/psc_100_mined_cards_manifest.json` (git-tracked summary & SHA-256 index)

Binary Record Layout (64 bytes per Mystery Word card, 16B header + 550 * 64B = 35,216B):
  - 8B:  64-bit SHA-256 word fingerprint (`<Q`)
  - 28B: 112 x 2-bit Encoder Orthogonal Niche Weights (10 specialists x 11 clues + 2 pad)
  - 24B: 96 x 2-bit Decoder Contrastive Inference Weights (11 target stems + 85 domain peers)
  - 4B:  `<BBH` (domain_id, calibrated_theta_u8, fitness_permille_u16)
"""

import collections
import hashlib
import json
import math
import os
import struct
import sys
import time
from typing import Dict, List

BIN_DIR = os.path.dirname(os.path.abspath(__file__))
if BIN_DIR not in sys.path:
    sys.path.insert(0, BIN_DIR)

import psc_100_just_one as j1  # noqa: E402
from psc_100_lexicon import JUST_ONE_LEXICON  # noqa: E402

REPO_ROOT = os.path.dirname(BIN_DIR)
DATA_DIR = os.path.join(REPO_ROOT, "data")
LOCAL_PACK_PATH = os.path.join(DATA_DIR, "psc_100_just_one_550_2bit.bin")
MANIFEST_PATH = os.path.join(DATA_DIR, "psc_100_mined_cards_manifest.json")
VAULT_DIR = "/mnt/fast_nvme/card_vault/ai_conversation_archive/psc_100_just_one_cards"
VAULT_PACK_PATH = os.path.join(VAULT_DIR, "psc_100_just_one_550_2bit.bin")

DOMAIN_IDS = {
    "psc_hardware": 0,
    "physics_space": 1,
    "nature_bio": 2,
    "history_culture": 3,
    "tools_everyday": 4,
}


def quantize_2bit_lane(values: List[float]) -> bytes:
    """
    Packs `len(values)` float salience weights (must be divisible by 4) into 2-bit
    quaternary codes (4 codes/byte):
      00 (0): suppressed / repelled (<= 0.35)
      01 (1): low / damped modal    (0.35 .. 1.25)
      10 (2): active niche          (1.25 .. 1.95)
      11 (3): primary / elite lock  (> 1.95)
    """
    assert len(values) % 4 == 0, "2-bit lane length must be a multiple of 4"
    out = bytearray()
    for idx in range(0, len(values), 4):
        byte_val = 0
        for sub in range(4):
            v = float(values[idx + sub])
            if v > 1.95:
                q = 3
            elif v > 1.25:
                q = 2
            elif v > 0.35:
                q = 1
            else:
                q = 0
            byte_val |= (q & 0x3) << (sub * 2)
        out.append(byte_val)
    return bytes(out)


def shannon_entropy_bytes(buf: bytes) -> float:
    if not buf:
        return 0.0
    counts = collections.Counter(buf)
    n = float(len(buf))
    ent = -sum((c / n) * math.log(c / n, 2) for c in counts.values())
    return round(ent / 8.0, 4)


def mine_psc100_micro_cards() -> Dict:
    t0 = time.time()
    state = j1.load_weights_state()
    if int(state.get("rounds_trained", 0)) == 0:
        j1.run_just_one_tournament(train_decks=480, eval_decks=40)
        state = j1.load_weights_state()

    all_words = sorted(JUST_ONE_LEXICON.keys())
    # Precompute 85 most frequent domain stems for dense 96-lane decoder slice packing
    stem_freq = sorted(
        j1.STEM_TO_WORDS.items(),
        key=lambda kv: (-len(kv[1]), kv[0]),
    )
    anchor_stems = [st for st, _ in stem_freq[:85]]

    squad_5 = ["rtx_cards", "dual_phi", "deepseek236", "qwen_math", "gemma4_synthesis"]
    mean_theta = sum(state["pass_theta"].values()) / float(len(state["pass_theta"]))
    theta_u8 = max(1, min(255, int(round(mean_theta * 255.0))))

    records_bytes = bytearray()
    elite_cards: List[Dict] = []
    solved_count = 0
    zero_collision_count = 0

    for word in all_words:
        kb = j1.ENCODER_KB[word]
        clue_11 = list(kb["modals"]) + list(kb["niches"])  # 3 modals + 8 niches = 11 clues

        # 1) Build 112-float Encoder Matrix (10 specialists x 11 clues = 110 + 2 norm lanes)
        enc_112: List[float] = []
        for aid in j1.AI_ID_LIST:
            persona = j1.JUST_ONE_AI_PERSONAS[aid]
            w_deltas = state.get("enc_deltas", {}).get(aid, {}).get(word, {})
            for m_i, m_tok in enumerate(kb["modals"]):
                enc_112.append(persona["modal_pull"] - 0.11 * m_i + float(w_deltas.get(m_tok, 0.0)))
            for n_i, n_tok in enumerate(kb["niches"]):
                enc_112.append(1.48 * persona["axis_bias"][n_i] + float(w_deltas.get(n_tok, 0.0)))
        enc_112.extend([mean_theta * 3.0, 2.0])
        enc_28b = quantize_2bit_lane(enc_112)

        # 2) Build 96-float Decoder Inference Vector (11 word stems + 85 anchor confuser stems)
        dec_96: List[float] = []
        for c_tok in clue_11:
            st = j1.normalize_clue_stem(c_tok)
            base_w = float(j1.DECODER_INVERTED_KB.get(st, {}).get(word, 0.0))
            lrn_w = float(state.get("dec_deltas", {}).get(st, {}).get(word, 0.0))
            dec_96.append(max(0.0, base_w + lrn_w))
        for st in anchor_stems:
            base_w = float(j1.DECODER_INVERTED_KB.get(st, {}).get(word, 0.0))
            lrn_w = float(state.get("dec_deltas", {}).get(st, {}).get(word, 0.0))
            dec_96.append(max(0.0, base_w + lrn_w))
        dec_24b = quantize_2bit_lane(dec_96)

        # Evaluate post-training 5-specialist round fitness
        rd = j1.play_just_one_round(word, squad_5, "omniverse_fused", state, True, True, True)
        if rd["outcome"] == "correct":
            solved_count += 1
        if rd["sieve"]["cancelled_count"] == 0:
            zero_collision_count += 1

        surv_ratio = rd["sieve"]["surviving_count"] / 5.0
        conf = float(rd["decoder"]["confidence"])
        fitness = round(0.55 * conf + 0.45 * surv_ratio, 4)
        fitness_u16 = max(0, min(1000, int(round(fitness * 1000.0))))

        word_hash64 = struct.unpack("<Q", hashlib.sha256(word.encode("utf-8")).digest()[:8])[0]
        dom_id = DOMAIN_IDS.get(JUST_ONE_LEXICON[word]["domain"], 0)
        meta_4b = struct.pack("<BBH", dom_id, theta_u8, fitness_u16)

        rec_64b = struct.pack("<Q", word_hash64) + enc_28b + dec_24b + meta_4b
        assert len(rec_64b) == 64
        records_bytes.extend(rec_64b)

        elite_cards.append({
            "word": word,
            "domain": JUST_ONE_LEXICON[word]["domain"],
            "card_id": JUST_ONE_LEXICON[word]["card_id"],
            "surviving_clues": rd["sieve"]["surviving_clues"],
            "confidence": conf,
            "fitness": fitness,
        })

    # 16-byte PHI1 (`1IHP` little-endian = 0x50484931) header + payload
    header_16b = struct.pack("<IIII", 0x50484931, 2, len(all_words), len(records_bytes))
    full_pack = header_16b + bytes(records_bytes)
    pack_sha256 = hashlib.sha256(full_pack).hexdigest()
    entropy = shannon_entropy_bytes(bytes(records_bytes))

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(LOCAL_PACK_PATH, "wb") as fh:
        fh.write(full_pack)

    vault_written = False
    try:
        os.makedirs(VAULT_DIR, exist_ok=True)
        with open(VAULT_PACK_PATH, "wb") as vfh:
            vfh.write(full_pack)
        vault_written = True
    except OSError:
        vault_written = False

    elite_cards.sort(key=lambda x: (-x["fitness"], x["word"]))
    manifest = {
        "schema": "psc-100-phi1-2bit-pack-v1",
        "mined_at": round(time.time(), 3),
        "elapsed_sec": round(time.time() - t0, 3),
        "magic": "1IHP (0x50484931)",
        "cards_mined": len(all_words),
        "record_bytes": 64,
        "pack_bytes": len(full_pack),
        "pack_sha256": pack_sha256,
        "payload_shannon_entropy": entropy,
        "local_pack_path": LOCAL_PACK_PATH,
        "vault_pack_path": VAULT_PACK_PATH if vault_written else None,
        "vault_synced": vault_written,
        "quantization": "2-bit quaternary (28B 10-agent Encoder Niches + 24B Decoder LVQ + 8B SHA + 4B Gate)",
        "post_train_5agent_solve_rate": round(solved_count / float(len(all_words)), 4),
        "zero_collision_words": zero_collision_count,
        "zero_collision_rate": round(zero_collision_count / float(len(all_words)), 4),
        "mean_calibrated_pass_theta": round(mean_theta, 4),
        "top_15_elite_cards": elite_cards[:15],
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as mfh:
        json.dump(manifest, mfh, indent=2)

    return manifest


if __name__ == "__main__":
    rep = mine_psc100_micro_cards()
    print(json.dumps({k: v for k, v in rep.items() if k != "top_15_elite_cards"}, indent=2))
