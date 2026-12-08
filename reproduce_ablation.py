#!/usr/bin/env python3
"""
Reproduces the 3-Game Ludological Signaling Trilogy across 0 shared clue scripts:
  - Game I   (PSC-96, Concept):     990 concepts x 118 non-verbal symbols (2x2 Pivot x Wire LVQ)
  - Game II  (PSC-100, Just One):   550 words x 5 parallel specialists (Anti-Collision Niche Repulsion)
  - Game III (PSC-101, Ransom-Baba): 240 non-commutative SPO+NOT clauses (75% identical BoW overlap)
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(ROOT, "bin"))

import psc_concept_frontic_trace as cft  # noqa: E402


def run_psc96():
    barrier = cft.audit_information_barrier()
    assert barrier["blind_barrier_verified"], "PSC-96 epistemic barrier check failed!"
    print("=== GAME I (PSC-96 · Concept): Epistemic Barrier & 990-Concept 2x2 Ablation ===")
    print("  Concepts evaluated : %d (identical scripts: %d/%d, mean Jaccard: %.2f%%, leaks: %d)" % (
        barrier["concepts_audited"],
        barrier["identical_icon_sets"],
        barrier["concepts_audited"],
        barrier["avg_jaccard_overlap"] * 100.0,
        barrier["slot_tag_leaks"],
    ))

    targets = sorted(cft.CONCEPT_LEXICON.keys())
    configs = [
        ("Strict Root + Unlearned", False, False),
        ("Strict Root + Wire LVQ",  False, True),
        ("Pragmatic Pivot + Unlearned", True, False),
        ("Pragmatic Pivot + Wire LVQ",  True, True),
    ]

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
    print()


def run_psc100():
    print("=== GAME II (PSC-100 · Just One): 550-Word Cooperative Anti-Collision Ablation ===")
    subprocess.check_call([sys.executable, os.path.join(ROOT, "bin", "psc_100_just_one.py"), "--audit-barrier"])
    rep_path = os.path.join(ROOT, "data", "psc_100_tournament_report.json")
    rep = json.load(open(rep_path, encoding="utf-8"))
    ab = rep["ablation"]
    rows = [
        ("Stage 0 · Untrained Mode Collapse", ab["stage0_untrained_mode_collapse"]),
        ("Stage 1 · Pass Gate Theta Only",    ab["stage1_pass_gate_calibrated_only"]),
        ("Stage 2 · Niche Repulsion + Gate",  ab["stage2_anti_collision_encoder_plus_gate"]),
        ("Stage 3 · Full Niche + Blind LVQ",  ab["stage3_full_closed_loop_inference_weights"]),
    ]
    print("%-34s | %-15s | %-12s | %-12s | %-8s" % ("Stage (40 Held-Out 13-Card Decks)", "Deck Score", "Dup Rate", "Surviving", "Burns"))
    print("-" * 92)
    for label, s in rows:
        print("%-34s | %5.2f/13 (%5.1f%%) | %9.2f%%   | %5.2f / 5.0  | %4d" % (
            label, s["avg_deck_score"], s["score_pct_of_13"],
            s["collision_rate"] * 100.0, s["avg_surviving_clues"], s["burned_penalty_cards"],
        ))
    print()


def run_psc101():
    print("=== GAME III (PSC-101 · Ransom-Baba): 240-Clause Non-Commutative SPO+NOT Ablation ===")
    rep_path = os.path.join(ROOT, "data", "psc_101_tournament_report.json")
    rep = json.load(open(rep_path, encoding="utf-8"))
    eb = rep["epistemic_barrier"]
    assert eb["barrier_intact"] and eb["shared_role_trees"] == 0
    print("  Clauses evaluated  : %d (shared role trees: %d, identical BoW overlap: %.1f%%)" % (
        eb["clauses_audited"], eb["shared_role_trees"], eb["bag_of_words_collision_pct"],
    ))
    ab = rep["ablation"]
    rows = [
        ("Stage 0 · Bag-of-Words Ceiling",      ab["stage0_bag_of_words_psc100_ceiling"]),
        ("Stage 1 · Untrained Scrambled Tiles", ab["stage1_untrained_scrambled_tiles"]),
        ("Stage 2 · Pos Sender + BoW Receiver", ab["stage2_trained_encoder_with_bow_decoder"]),
        ("Stage 3 · Full Slot + Bigram + LVQ",  ab["stage3_full_positional_and_bigram_weights"]),
    ]
    print("%-36s | %-14s | %-12s | %-10s | %-10s" % ("Stage (240 SPO+NOT Clauses)", "World-State", "Grammar", "Role-Swap", "Score"))
    print("-" * 92)
    for label, s in rows:
        print("%-36s | %10.2f%%    | %9.2f%%   | %8.2f%%  | %+4d/%d" % (
            label, s["exact_state_acc"] * 100.0, s["exact_grammar_rate"] * 100.0,
            s["role_swap_rate"] * 100.0, s["total_points"], s["max_points"],
        ))
    print()



def run_psc102():
    print("=== GAME IV (PSC-102 · Zero-Shot + Taboo + Byzantine): 110 Unseen Concepts (592B Pack) ===")
    rep_path = os.path.join(ROOT, "data", "psc_102_zero_shot_report.json")
    rep = json.load(open(rep_path, encoding="utf-8"))
    zl = rep["zero_leakage_audit"]
    assert zl["zero_leakage_verified"] and zl["split_overlap"] == 0 and zl["unseen_strings_in_weights"] == 0
    print("  Split verified     : %d train / %d unseen (overlap: %d, shared params: %d = %dB 2-bit)" % (
        zl["train_concepts"], zl["unseen_test_concepts"], zl["split_overlap"],
        zl["total_shared_float_params"], rep["phi1_2bit_pack"]["pack_bytes"],
    ))
    ab = rep["unseen_110_test_ablation"]
    rows = [
        ("Stage 0a · Untrained Clean Unseen",      ab["stage0_untrained_clean_unseen"]),
        ("Stage 1  · Trained Zero-Shot Clean",     ab["stage1_trained_zero_shot_clean"]),
        ("Stage 2a · Trained + Taboo Depth 1",     ab["stage2_trained_zero_shot_taboo_depth1"]),
        ("Stage 2b · Trained + Taboo Depth 2",     ab["stage2_trained_zero_shot_taboo_depth2"]),
        ("Stage 3a · Taboo-1 + Traitor (No Attn)", ab["stage3a_taboo1_plus_traitor_NO_clique_attn"]),
        ("Stage 3b · Taboo-1 + Traitor + KxK Attn",ab["stage3b_taboo1_plus_traitor_WITH_clique_attn"]),
    ]
    print("%-38s | %-10s | %-10s | %-10s | %-12s" % ("Stage (110 Unseen Concepts)", "Solve", "Deck(/13)", "Dup Rate", "Traitor Catch"))
    print("-" * 92)
    for label, s in rows:
        td = ("%.2f%%" % (s["traitor_detection_rate"] * 100.0)) if s["traitor_detection_rate"] is not None else "  —   "
        print("%-38s | %7.2f%%   | %6.2f/13  | %7.2f%%   | %10s" % (
            label, s["solve_rate"] * 100.0, s["avg_13card_deck_score"], s["collision_rate"] * 100.0, td,
        ))
    print()


def run_psc103():
    print("=== GAME V (PSC-103 · Dialect Drift + J/Q/K/A Fold): 3-Age Unseen Evaluation (912B Pack) ===")
    rep_path = os.path.join(ROOT, "data", "psc_103_dialect_report.json")
    rep = json.load(open(rep_path, encoding="utf-8"))
    es = rep["epistemic_split"]
    assert es["word_overlap"] == 0
    print("  Split verified     : %d train / %d unseen (overlap: %d, pack: %dB = %d x 64B PHI1 cards)" % (
        es["train_concepts"], es["unseen_test_concepts"], es["word_overlap"],
        rep["pack_2bit"]["total_bytes"], rep["pack_2bit"]["num_64b_cards"],
    ))
    ab = rep["ablation"]
    rows = [
        ("Age I   · Isolation Genesis",          ab["age1_isolation_genesis"]),
        ("Age II  · 60% Drift (Frozen Static)",  ab["age2_drift_frozen_static"]),
        ("Age II  · 60% Drift (2-Bit LVQ)",      ab["age2_drift_adapted_lvq"]),
        ("Age III · Retired + JQKA (Unfolded)",  ab["age3_sticky_unfolded"]),
        ("Age III · Retired + JQKA (Folded)",    ab["age3_folded"]),
    ]
    print("%-36s | %-10s | %-9s | %-11s | %-14s" % ("Regime (110 Unseen Concepts)", "HonestSolve", "Deck(/13)", "GhostBleed", "JQKA FalseClaim"))
    print("-" * 92)
    for label, s in rows:
        print("%-36s | %8.2f%%  | %5.2f/13  | %8.2f%%   | %9.2f%% (%2d ref)" % (
            label,
            s["solve_rate_honest"] * 100.0,
            s["mean_13card_score"],
            s["dead_slang_bleed_rate"] * 100.0,
            s["false_assertion_rate_on_interrupts"] * 100.0,
            s["clean_audit_refusals"],
        ))
    print()


def main():
    ap = argparse.ArgumentParser(description="Reproduce the 5-Part Ludological Signaling Suite")
    ap.add_argument("--game", choices=["all", "psc96", "psc100", "psc101", "psc102", "psc103"], default="all")
    args = ap.parse_args()
    if args.game in ("all", "psc96"):
        run_psc96()
    if args.game in ("all", "psc100"):
        run_psc100()
    if args.game in ("all", "psc101"):
        run_psc101()
    if args.game in ("all", "psc102"):
        run_psc102()
    if args.game in ("all", "psc103"):
        run_psc103()


if __name__ == "__main__":
    main()
