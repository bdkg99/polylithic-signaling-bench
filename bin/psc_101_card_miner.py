#!/usr/bin/env python3
"""
PSC-101 TLM Micro-Card Miner (2-Bit PHI1 Quantized Word-Sequencing Weight Packager)

Compiles the learned PSC-101 *Ransom-Baba* Positional Role-Slot Weights,
Asymmetric Directed POS Bigram Matrix (`W[u->v] != W[v->u]`), and Blind Decoder
Relative-Offset Kernels across all 240 Minimal-Contrast Clauses into native
2-bit `PHI1` (`0x50484931` / `1IHP`) quantized micro-card `.bin` shards in:
  1. `/mnt/fast_nvme/card_vault/ai_conversation_archive/psc_101_word_sequence_cards/`
  2. `data/psc_101_word_seq_240_2bit.bin`
  3. `data/psc_101_mined_cards_manifest.json`

Binary Record Layout (64 bytes per clause card, 16B header + 240 * 64B = 15,376B):
  - 8B:  64-bit SHA-256 clause fingerprint (`<Q`)
  - 28B: 112 x 2-bit Encoder Slot (36) + Asymmetric Bigram (16) + Tile Trajectory (60)
  - 24B: 96 x 2-bit Decoder Noun-Verb Offset (22) + Mod-Noun (9) + Neg-Verb (9) + State Hash (56)
  - 4B:  `<BBH` (domain_id, variant_and_neg_flags, fitness_permille_u16)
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

import psc_101_word_sequencer as ws  # noqa: E402

REPO_ROOT = os.path.dirname(BIN_DIR)
DATA_DIR = os.path.join(REPO_ROOT, "data")
LOCAL_PACK_PATH = os.path.join(DATA_DIR, "psc_101_word_seq_240_2bit.bin")
MANIFEST_PATH = os.path.join(DATA_DIR, "psc_101_mined_cards_manifest.json")
VAULT_DIR = "/mnt/fast_nvme/card_vault/ai_conversation_archive/psc_101_word_sequence_cards"
VAULT_PACK_PATH = os.path.join(VAULT_DIR, "psc_101_word_seq_240_2bit.bin")

DOMAIN_IDS = {
    "psc_hardware": 0,
    "cyber_network": 1,
    "physics_science": 2,
    "nature_ecology": 3,
    "headline_classic": 4,
}
VARIANT_IDS = {"FWD_POS": 0, "REV_POS": 1, "FWD_NEG": 2, "MOD_SWAP": 3}


def quantize_signed_2bit(values: List[float]) -> bytes:
    """
    Packs signed positional/transition weights into 2-bit quaternary codes (4 codes/byte):
      00 (0): anti-grammatical / repelled (< -0.15)
      01 (1): neutral / inactive          (-0.15 .. 0.35)
      10 (2): active valid transition     (0.35 .. 1.65)
      11 (3): locked canonical slot/edge  (> 1.65)
    """
    assert len(values) % 4 == 0
    out = bytearray()
    for idx in range(0, len(values), 4):
        b = 0
        for sub in range(4):
            v = float(values[idx + sub])
            if v > 1.65:
                q = 3
            elif v > 0.35:
                q = 2
            elif v >= -0.15:
                q = 1
            else:
                q = 0
            b |= (q & 0x3) << (sub * 2)
        out.append(b)
    return bytes(out)


def shannon_entropy_bytes(buf: bytes) -> float:
    if not buf:
        return 0.0
    counts = collections.Counter(buf)
    n = float(len(buf))
    ent = -sum((c / n) * math.log(c / n, 2) for c in counts.values())
    return round(ent / 8.0, 4)


def mine_psc101_micro_cards() -> Dict:
    t0 = time.time()
    state = ws.load_sequence_weights()
    if int(state.get("rounds_trained", 0)) == 0:
        ws.run_psc101_tournament(train_rounds=720)
        state = ws.load_sequence_weights()

    # Shared learned 36-lane Encoder Role-Slot + 16-lane Asymmetric POS Bigram = 52 lanes
    shared_enc_52: List[float] = []
    for r in ws.ROLES:
        shared_enc_52.extend(state["enc_slot_weights"][r])
    for u in ws.POS_TAGS:
        for v in ws.POS_TAGS:
            shared_enc_52.append(state["pos_bigram"]["%s->%s" % (u, v)])

    # Shared learned 40-lane Decoder Relative-Offset Kernels (22 noun-verb + 9 mod-noun + 9 neg-verb)
    shared_dec_40: List[float] = []
    for r in ("SUBJ", "OBJ"):
        for d in range(-5, 6):
            shared_dec_40.append(state["dec_noun_verb_offset"][r][str(d)])
    for d in range(-4, 5):
        shared_dec_40.append(state["dec_mod_noun_offset"][str(d)])
    for d in range(-4, 5):
        shared_dec_40.append(state["dec_neg_verb_offset"][str(d)])

    records_bytes = bytearray()
    exact_count = 0
    elite_cards: List[Dict] = []

    for cid in ws.CLAUSE_ID_LIST:
        rd = ws.evaluate_clause_round(cid, "rtx_cards", "omniverse_fused", state, True, "learned")
        if rd["exact_state"] and rd["encoder"]["exact_grammar"]:
            exact_count += 1

        # 60 clause-specific trajectory lanes (12 tray magnets x 5 slot projections) -> 52 + 60 = 112 lanes (28B)
        tray = rd["magnet_tray"]
        seq = rd["encoder"]["tokens"]
        traj_60: List[float] = []
        for t_i in range(12):
            tok = tray[t_i] if t_i < len(tray) else ""
            for s_i in range(5):
                if s_i < len(seq) and seq[s_i] == tok:
                    traj_60.append(2.5)
                elif tok in seq:
                    traj_60.append(0.6)
                else:
                    traj_60.append(-0.5)
        enc_28b = quantize_signed_2bit(shared_enc_52 + traj_60)

        # 56 clause-specific SPO+Negation fingerprint lanes -> 40 + 56 = 96 lanes (24B)
        h_clause = hashlib.sha256(rd["gold_text"].encode("utf-8")).digest()
        fp_56 = [((h_clause[i % 32] >> (i % 6)) & 0x3) - 0.5 for i in range(56)]
        dec_24b = quantize_signed_2bit(shared_dec_40 + fp_56)

        fitness = 1.0 if (rd["exact_state"] and rd["encoder"]["exact_grammar"]) else (0.5 if rd["exact_state"] else 0.0)
        fitness_u16 = int(round(fitness * 1000.0))
        dom_id = DOMAIN_IDS.get(rd["domain"], 0)
        var_flags = (VARIANT_IDS.get(rd["variant"], 0) & 0x7) | (0x80 if rd["gold_state"]["neg"] else 0x00)

        cid_hash64 = struct.unpack("<Q", hashlib.sha256(cid.encode("utf-8")).digest()[:8])[0]
        rec_64b = struct.pack("<Q", cid_hash64) + enc_28b + dec_24b + struct.pack("<BBH", dom_id, var_flags, fitness_u16)
        assert len(rec_64b) == 64
        records_bytes.extend(rec_64b)

        elite_cards.append({
            "clause_id": cid,
            "variant": rd["variant"],
            "wire_text": rd["encoder"]["wire_text"],
            "fitness": fitness,
        })

    header_16b = struct.pack("<IIII", 0x50484931, 2, len(ws.CLAUSE_ID_LIST), len(records_bytes))
    full_pack = header_16b + bytes(records_bytes)
    pack_sha256 = hashlib.sha256(full_pack).hexdigest()
    entropy = shannon_entropy_bytes(bytes(records_bytes))

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(LOCAL_PACK_PATH, "wb") as fh:
        fh.write(full_pack)

    vault_synced = False
    try:
        os.makedirs(VAULT_DIR, exist_ok=True)
        with open(VAULT_PACK_PATH, "wb") as vfh:
            vfh.write(full_pack)
        vault_synced = True
    except OSError:
        vault_synced = False

    manifest = {
        "schema": "psc-101-phi1-2bit-pack-v1",
        "mined_at": round(time.time(), 3),
        "elapsed_sec": round(time.time() - t0, 3),
        "magic": "1IHP (0x50484931)",
        "cards_mined": len(ws.CLAUSE_ID_LIST),
        "record_bytes": 64,
        "pack_bytes": len(full_pack),
        "pack_sha256": pack_sha256,
        "payload_shannon_entropy": entropy,
        "local_pack_path": LOCAL_PACK_PATH,
        "vault_pack_path": VAULT_PACK_PATH if vault_synced else None,
        "vault_synced": vault_synced,
        "quantization": "2-bit quaternary (28B Positional Slot + Asymmetric Bigram + 24B Relative-Offset SPO + 8B SHA + 4B Flags)",
        "exact_execution_rate": round(exact_count / float(len(ws.CLAUSE_ID_LIST)), 4),
        "sample_cards": elite_cards[:12],
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as mfh:
        json.dump(manifest, mfh, indent=2)
    return manifest


if __name__ == "__main__":
    rep = mine_psc101_micro_cards()
    print(json.dumps({k: v for k, v in rep.items() if k != "sample_cards"}, indent=2))
