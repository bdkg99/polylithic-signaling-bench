#!/usr/bin/env python3
"""
Reproduces the PSC-96 2x2 non-verbal Lewis-signaling ablation across all 990 concepts:
  1. Verifies epistemic separation between Encoder lexicon and Decoder KB (0/990 shared scripts).
  2. Evaluates all 4 combinations of (Pragmatic ?-Category Pivoting) x (Wire-Only LVQ).
  3. Reports overall accuracy, Same-Root (728 concepts), and Shifted-Root (262 concepts) breakdown.
"""
import os
import sys

ROOT = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(ROOT, "bin"))

import psc_concept_frontic_trace as cft  # noqa: E402


def main():
    barrier = cft.audit_information_barrier()
    assert barrier["blind_barrier_verified"], "Epistemic barrier check failed!"
    print("=== 1. Epistemic Barrier Verification ===")
    print("  Concepts evaluated : %d" % barrier["concepts_audited"])
    print("  Identical scripts  : %d / %d" % (barrier["identical_icon_sets"], barrier["concepts_audited"]))
    print("  Mean Jaccard       : %.2f%%" % (barrier["avg_jaccard_overlap"] * 100.0))
    print("  Slot-tag leaks     : %d" % barrier["slot_tag_leaks"])
    print()

    targets = sorted(cft.CONCEPT_LEXICON.keys())
    configs = [
        ("Strict Root + Unlearned", False, False),
        ("Strict Root + Wire LVQ",  False, True),
        ("Pragmatic Pivot + Unlearned", True, False),
        ("Pragmatic Pivot + Wire LVQ",  True, True),
    ]

    print("=== 2. 990-Concept 2x2 Ablation (omniverse_fused -> omniverse_fused) ===")
    print("%-30s | %-14s | %-14s | %-14s" % ("Configuration", "Overall (990)", "Same-? (728)", "Shifted-? (262)"))
    print("-" * 80)

    for label, allow_pivot, use_learned in configs:
        cft.invalidate_learned_cache()
        ok_all = ok_same = ok_shift = n_same = n_shift = 0
        for t in targets:
            enc_head = cft.CONCEPT_LEXICON[t]["main"][0]
            dec_feats = dict(cft.DECODER_KB[t])
            dec_head = max(dec_feats.items(), key=lambda kv: kv[1])[0]
            same_root = (enc_head == dec_head)

            res = cft.run_ai_duel(
                t, "omniverse_fused", "omniverse_fused",
                ambiguity=0.0, use_learned=use_learned, allow_pivot=allow_pivot,
            )
            solved = 1 if res["solved"] else 0
            ok_all += solved
            if same_root:
                n_same += 1
                ok_same += solved
            else:
                n_shift += 1
                ok_shift += solved

        print("%-30s | %3d (%6.2f%%) | %3d (%6.2f%%) | %3d (%6.2f%%)" % (
            label,
            ok_all, 100.0 * ok_all / len(targets),
            ok_same, 100.0 * ok_same / max(1, n_same),
            ok_shift, 100.0 * ok_shift / max(1, n_shift),
        ))


if __name__ == "__main__":
    main()
