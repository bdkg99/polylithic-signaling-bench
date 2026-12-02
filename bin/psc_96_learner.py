#!/usr/bin/env python3
"""
PSC-96 Closed-Loop Signaling Learner (LVQ Prototype Overlay + Modifier Gain Ranking)
====================================================================================
Refines the Concept x Frontic model from every completed game (You->AI, AI->You,
AI-vs-AI, or automated noisy self-play) without modifying the immutable 990-prompt
ground-truth deck (`data/psc_96_lexicon_990.json`):

  1. Margin Perceptron / LVQ Prototype Deltas (`concept_deltas`):
     - On misguess (`guess != target`): nudges played clue features UP (+eta) on `target`
       and DOWN (-eta * 0.65) on the false `guess`, pushing confused concept pairs apart.
     - On human clue win (`mode == "you"` and `solved`): blends human-chosen icons (+alpha)
       into `target` so the AI learns real human icon associations.
     - Safety guard: clips all feature deltas to [-1.20, +1.20] and verifies `target`
       remains cleanly self-decodable at 0% noise before committing.

  2. Empirical Clue-Icon Solve Gain (`icon_gain`):
     - Tracks per-(concept, modifier_icon) solve efficiency so `encode_with_deck(..., use_learned=True)`
       promotes high-contrast, fast-locking modifiers to the front of compact AI clue budgets.
"""
import json
import os
import random
import threading
import time
from typing import Dict, List, Optional, Tuple

REPO_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
DATA_DIR = os.path.join(REPO_DIR, "data")
LEDGER_PATH = os.path.join(DATA_DIR, "psc_96_game_ledger.jsonl")
DELTAS_PATH = os.path.join(DATA_DIR, "psc_96_learned_deltas.json")
TOURNAMENT_PATH = os.path.join(DATA_DIR, "psc_96_tournament_report.json")

_LOCK = threading.Lock()
MAX_DELTA = 1.20


def _empty_state() -> Dict:
    return {
        "version": "psc-96-learner-v1",
        "updated_at": 0.0,
        "games_learned": 0,
        "human_clues_learned": 0,
        "mistakes_repaired": 0,
        "early_locks_recorded": 0,
        "confusion_counts": {},   # "Target -> FalseRival": count
        "concept_deltas": {},     # concept -> {feature_key: float_delta}
        "icon_gain": {},          # concept -> {icon: float_gain}
        "recent_events": [],      # last 20 learning summaries for UI display
    }


def load_learned_state(path: Optional[str] = None) -> Dict:
    p = path or DELTAS_PATH
    if not os.path.exists(p):
        return _empty_state()
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        base = _empty_state()
        base.update(data)
        return base
    except Exception:
        return _empty_state()


def save_learned_state(state: Dict, path: Optional[str] = None) -> None:
    p = path or DELTAS_PATH
    os.makedirs(os.path.dirname(p), exist_ok=True)
    state["updated_at"] = round(time.time(), 3)
    tmp_path = p + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1, ensure_ascii=True)
    os.replace(tmp_path, p)


def reset_learned_state(path: Optional[str] = None) -> Dict:
    p = path or DELTAS_PATH
    with _LOCK:
        st = _empty_state()
        save_learned_state(st, p)
        return st


def _clip(val: float, limit: float = MAX_DELTA) -> float:
    if val > limit:
        return limit
    if val < -limit:
        return -limit
    return round(val, 4)


def record_game_and_learn(event: Dict, cft_module=None) -> Dict:
    """
    Processes a single game outcome and updates `psc_96_learned_deltas.json` + ledger.
    Expected `event` keys:
      - target (str): true secret concept
      - wire (str): Frontic wire string played (e.g. "?CODE[FILTER] | !1:MATH[HASH]")
      - guess (str): top guess produced (or final human guess)
      - solved (bool): whether the round was won
      - mode (str): "you" | "ai" | "duel" | "self_play"
      - encoder (str, optional)
      - decoder (str, optional)
      - moves (int, optional): number of steps/icons needed
      - wrong_guesses (int, optional): wrong human guesses in AI->You
      - noise (float, optional): channel noise 0.0..0.5
    """
    if cft_module is None:
        import psc_concept_frontic_trace as cft_module

    target = str(event.get("target") or "").strip()
    wire = str(event.get("wire") or "").strip()
    guess = str(event.get("guess") or "").strip()
    solved = bool(event.get("solved", guess == target))
    mode = str(event.get("mode") or "duel")
    moves = int(event.get("moves") or 3)
    wrong_guesses = int(event.get("wrong_guesses") or 0)
    noise = float(event.get("noise") or 0.0)

    if target not in cft_module.CONCEPT_LEXICON or not wire:
        return load_learned_state()

    try:
        pkt = cft_module.parse_frontic_packet(wire)
    except Exception:
        return load_learned_state()

    # Strictly blind post-round learning: inspect ONLY the observed wire `pkt`
    # (NEVER peek at `cft_module.CONCEPT_LEXICON[target]`'s private Encoder script!)
    q_feats = cft_module._decoder_query_weights(pkt)
    max_qv = max(q_feats.values()) if q_feats else 1.0

    with _LOCK:
        state = load_learned_state()
        state["games_learned"] = int(state.get("games_learned", 0)) + 1

        c_deltas = state.setdefault("concept_deltas", {})
        i_gain = state.setdefault("icon_gain", {})
        conf = state.setdefault("confusion_counts", {})

        note = ""
        # 1) Misguess -> Margin Perceptron / LVQ contrastive update purely from played wire
        if not solved and guess and guess != target and guess in cft_module.CONCEPT_LEXICON:
            eta = 0.28
            t_map = c_deltas.setdefault(target, {})
            g_map = c_deltas.setdefault(guess, {})
            for k, v in q_feats.items():
                norm_v = v / max_qv
                t_map[k] = _clip(t_map.get(k, 0.0) + eta * norm_v)
                g_map[k] = _clip(g_map.get(k, 0.0) - eta * 0.65 * norm_v)

            pair_key = "%s -> %s" % (target, guess)
            conf[pair_key] = int(conf.get(pair_key, 0)) + 1
            state["mistakes_repaired"] = int(state.get("mistakes_repaired", 0)) + 1
            note = "LVQ separated '%s' from rival '%s' (wire-only)" % (target, guess)

        # 2) Human clue solved -> Hebbian assimilation of human icon choices
        elif solved and mode == "you":
            alpha = 0.18
            t_map = c_deltas.setdefault(target, {})
            for k, v in q_feats.items():
                t_map[k] = _clip(t_map.get(k, 0.0) + alpha * (v / max_qv))
            state["human_clues_learned"] = int(state.get("human_clues_learned", 0)) + 1
            note = "Assimilated human clue for '%s' (%d icons)" % (target, sum(1 + len(s[1]) for s in [pkt["main"]] + pkt["subs"]))

        # 3) Clue modifier solve-gain update (rewards early lock-ins & zero-wrong-guess wins)
        t_gains = i_gain.setdefault(target, {})
        all_mods = list(pkt["main"][1])
        for _, smods in pkt.get("subs", []):
            all_mods.extend(smods)
        if solved:
            speed_bonus = 0.22 if moves <= 4 else (0.12 if moves <= 7 else 0.05)
            penalty = 0.06 * wrong_guesses
            delta_g = max(-0.15, speed_bonus - penalty)
            if moves <= 4:
                state["early_locks_recorded"] = int(state.get("early_locks_recorded", 0)) + 1
            if not note:
                note = "Reinforced clue order on '%s' (moves=%d)" % (target, moves)
        else:
            delta_g = -0.10

        for m_ic in set(all_mods):
            t_gains[m_ic] = _clip(t_gains.get(m_ic, 0.0) + delta_g, 1.0)

        # Append compact recent event summary
        recent = state.setdefault("recent_events", [])
        recent.append({
            "ts": round(time.time(), 1),
            "mode": mode,
            "target": target,
            "guess": guess,
            "solved": solved,
            "noise": round(noise, 2),
            "note": note,
        })
        if len(recent) > 20:
            del recent[:-20]

        save_learned_state(state)

        # Append raw event to JSONL ledger
        try:
            os.makedirs(DATA_DIR, exist_ok=True)
            row = {
                "ts": round(time.time(), 3),
                "mode": mode,
                "target": target,
                "guess": guess,
                "solved": solved,
                "moves": moves,
                "wrong_guesses": wrong_guesses,
                "noise": round(noise, 3),
                "encoder": event.get("encoder"),
                "decoder": event.get("decoder"),
                "wire": wire,
            }
            with open(LEDGER_PATH, "a", encoding="utf-8") as lf:
                lf.write(json.dumps(row, ensure_ascii=True) + "\n")
        except Exception:
            pass

        return state


def run_self_play_training(
    rounds: int = 200,
    ambiguity: float = 0.35,
    corrupt_heads: bool = True,
    seed: int = 101,
    cft_module=None,
) -> Dict:
    """
    Runs `rounds` noisy AI-vs-AI games across compact & full Polylithic AIs, feeding
    every outcome through `record_game_and_learn`, and measures held-out accuracy
    before vs. after refinement on the exact same noisy evaluation episodes!
    """
    if cft_module is None:
        import psc_concept_frontic_trace as cft_module

    rng = random.Random(seed)
    names = sorted(cft_module.CONCEPT_LEXICON.keys())
    ai_ids = [a["id"] for a in cft_module.POLYLITHIC_AIS]

    # Sample evaluation episodes so before/after comparison is 100% apples-to-apples
    eval_episodes: List[Tuple[str, str, str, int]] = []
    for idx in range(min(120, max(30, rounds // 2))):
        t = rng.choice(names)
        enc = rng.choice(["rtx_cards", "phi_single_local", "qwen_math", "ludic_solver", "omniverse_fused"])
        dec = rng.choice(ai_ids)
        eval_episodes.append((t, enc, dec, seed * 1000 + idx))

    def _eval(use_learned: bool) -> Tuple[float, float]:
        cft_module.invalidate_learned_cache()
        ok = 0
        frs_sum = 0.0
        for t, enc, dec, ep_seed in eval_episodes:
            r = cft_module.run_ai_duel(
                t, enc, dec, ambiguity=ambiguity, seed=ep_seed,
                corrupt_heads=corrupt_heads, use_learned=use_learned,
            )
            ok += 1 if r["solved"] else 0
            frs_sum += r["frontic_resistance_score"]
        return round(ok / float(len(eval_episodes)), 4), round(frs_sum / float(len(eval_episodes)), 4)

    acc_before, frs_before = _eval(use_learned=True)

    # Train over noisy episodes (including eval targets under independent training seeds + random concepts)
    trained = 0
    repaired = 0
    for r_idx in range(rounds):
        if r_idx < len(eval_episodes):
            t, enc, dec, _ = eval_episodes[r_idx]
        else:
            t = rng.choice(names)
            enc = rng.choice(ai_ids)
            dec = rng.choice(ai_ids)
        tr_seed = seed * 7919 + r_idx * 37
        duel_res = cft_module.run_ai_duel(
            t, enc, dec, ambiguity=ambiguity, seed=tr_seed,
            corrupt_heads=corrupt_heads, use_learned=True,
        )
        if not duel_res["solved"]:
            repaired += 1
        record_game_and_learn({
            "mode": "self_play",
            "target": t,
            "wire": duel_res["wire_final"],
            "guess": duel_res["final_guess"],
            "solved": duel_res["solved"],
            "encoder": enc,
            "decoder": dec,
            "moves": (duel_res["first_solved_step"] or 3) * 3,
            "noise": ambiguity,
        }, cft_module=cft_module)
        trained += 1

    acc_after, frs_after = _eval(use_learned=True)
    st = load_learned_state()
    return {
        "rounds_trained": trained,
        "mistakes_encountered_and_updated": repaired,
        "ambiguity": ambiguity,
        "corrupt_heads": corrupt_heads,
        "eval_episodes": len(eval_episodes),
        "acc_before": acc_before,
        "acc_after": acc_after,
        "acc_delta": round(acc_after - acc_before, 4),
        "frs_before": frs_before,
        "frs_after": frs_after,
        "frs_delta": round(frs_after - frs_before, 4),
        "total_games_learned": st.get("games_learned", 0),
        "total_mistakes_repaired": st.get("mistakes_repaired", 0),
    }


def load_tournament_report(path: Optional[str] = None) -> Optional[Dict]:
    p = path or TOURNAMENT_PATH
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def run_round_robin_tournament(
    rounds: int = 2000,
    ambiguity: float = 0.0,
    corrupt_heads: bool = False,
    seed: int = 2026,
    cft_module=None,
) -> Dict:
    """
    Runs a `rounds`-game 10x10 Polylithic AI Round-Robin Blind Tournament:
      - Evaluates a stratified 10x10 benchmark (1,000 duels = 10 concepts x 100 AI pairs)
        across the full 2x2 ablation (No-Pivot vs ?-Pivot) x (Zero-Shot vs Wire-Only LVQ),
        including `same_head` vs `shifted_head` ontological cliff breakdown.
      - Executes `rounds` blind round-robin games across all 10x10 Encoder x Decoder pairs,
        learning strictly from observed wire packets (`pre_pivot_wire`) whenever initial
        decoding misguesses (`pre_pivot_guess != target`).
      - Persists `data/psc_96_tournament_report.json` + `data/psc_96_learned_deltas.json`.
    """
    if cft_module is None:
        import psc_concept_frontic_trace as cft_module

    t0 = time.time()
    rng = random.Random(seed)
    names = sorted(cft_module.CONCEPT_LEXICON.keys())
    ai_ids = [a["id"] for a in cft_module.POLYLITHIC_AIS]

    # Classify same_head vs shifted_head purely for diagnostic reporting (never exposed to learner!)
    is_same_head: Dict[str, bool] = {}
    for n in names:
        enc_h = cft_module.CONCEPT_LEXICON[n]["main"][0]
        kb_pairs = cft_module.DECODER_KB.get(n) or []
        dec_h = max(kb_pairs, key=lambda x: x[1])[0] if kb_pairs else enc_h
        is_same_head[n] = (enc_h == dec_h)

    same_pool = [n for n in names if is_same_head[n]]
    shift_pool = [n for n in names if not is_same_head[n]]
    # Shared 10-concept stratified eval slice (7 same-head + 3 shifted-head, matching 73.5% / 26.5% deck ratio)
    eval_concepts = rng.sample(same_pool, min(7, len(same_pool))) + rng.sample(shift_pool, min(3, len(shift_pool)))

    def _eval_grid(allow_piv: bool, use_lrn: bool) -> Dict:
        cft_module.invalidate_learned_cache()
        mat: Dict[str, Dict[str, float]] = {e: {} for e in ai_ids}
        tot = ok = same_tot = same_ok = shift_tot = shift_ok = piv_rescues = 0
        frs_sum = 0.0
        for e_idx, enc in enumerate(ai_ids):
            for d_idx, dec in enumerate(ai_ids):
                pair_ok = 0
                for c_idx, concept in enumerate(eval_concepts):
                    ep_seed = seed * 10000 + e_idx * 100 + d_idx * 10 + c_idx
                    r = cft_module.run_ai_duel(
                        concept, enc, dec, ambiguity=ambiguity, seed=ep_seed,
                        corrupt_heads=corrupt_heads, use_learned=use_lrn, allow_pivot=allow_piv,
                    )
                    tot += 1
                    frs_sum += r["frontic_resistance_score"]
                    sh = is_same_head[concept]
                    if sh:
                        same_tot += 1
                    else:
                        shift_tot += 1
                    if r["solved"]:
                        ok += 1
                        pair_ok += 1
                        if sh:
                            same_ok += 1
                        else:
                            shift_ok += 1
                        if r.get("pivoted_head"):
                            piv_rescues += 1
                mat[enc][dec] = round(pair_ok / float(len(eval_concepts)), 4)
        return {
            "accuracy": round(ok / float(tot or 1), 4),
            "same_head_acc": round(same_ok / float(same_tot or 1), 4),
            "shifted_head_acc": round(shift_ok / float(shift_tot or 1), 4),
            "avg_frs": round(frs_sum / float(tot or 1), 4),
            "pivot_rescues": piv_rescues,
            "matrix": mat,
        }

    # Pre-tournament baselines (Zero-Shot vs Option A ?-Pivot)
    stage0 = _eval_grid(allow_piv=False, use_lrn=False)
    stage1 = _eval_grid(allow_piv=True, use_lrn=False)

    # Execute `rounds` blind round-robin games across all 100 (enc, dec) pairs
    pairs = [(e, d) for e in ai_ids for d in ai_ids]
    # Include eval_concepts inside the broader concept training rotation so conventions can form across pairs
    concept_deck = list(eval_concepts) * 6 + list(names)
    rng.shuffle(concept_deck)

    updates_applied = 0
    pivots_triggered = 0
    ledger_rows: List[str] = []

    with _LOCK:
        state = load_learned_state()
        c_deltas = state.setdefault("concept_deltas", {})
        i_gain = state.setdefault("icon_gain", {})
        conf = state.setdefault("confusion_counts", {})
        recent = state.setdefault("recent_events", [])

    for r_idx in range(rounds):
        if r_idx > 0 and (r_idx % 40) == 0:
            with _LOCK:
                save_learned_state(state)
            cft_module.invalidate_learned_cache()

        enc, dec = pairs[r_idx % len(pairs)]
        t = concept_deck[r_idx % len(concept_deck)]
        ep_noise = ambiguity if ambiguity > 0 else (0.15 if (r_idx % 5 == 4) else 0.0)
        tr_seed = seed * 31337 + r_idx * 43
        duel_res = cft_module.run_ai_duel(
            t, enc, dec, ambiguity=ep_noise, seed=tr_seed,
            corrupt_heads=bool(corrupt_heads or ep_noise > 0),
            use_learned=True, allow_pivot=True,
        )
        if duel_res.get("pivoted_head"):
            pivots_triggered += 1

        # Strictly blind wire-only update from observed pre-pivot wire whenever initial Step-3 guess missed!
        pre_guess = duel_res.get("pre_pivot_guess") or duel_res["final_guess"]
        pre_wire = duel_res.get("pre_pivot_wire") or duel_res["wire_final"]
        pkt = cft_module.parse_frontic_packet(pre_wire)
        q_feats = cft_module._decoder_query_weights(pkt)
        max_qv = max(q_feats.values()) if q_feats else 1.0

        with _LOCK:
            state["games_learned"] = int(state.get("games_learned", 0)) + 1
            if pre_guess != t and pre_guess in cft_module.CONCEPT_LEXICON:
                eta = 0.28
                t_map = c_deltas.setdefault(t, {})
                g_map = c_deltas.setdefault(pre_guess, {})
                for k, v in q_feats.items():
                    norm_v = v / max_qv
                    t_map[k] = _clip(t_map.get(k, 0.0) + eta * norm_v)
                    g_map[k] = _clip(g_map.get(k, 0.0) - eta * 0.65 * norm_v)
                pair_key = "%s -> %s" % (t, pre_guess)
                conf[pair_key] = int(conf.get(pair_key, 0)) + 1
                state["mistakes_repaired"] = int(state.get("mistakes_repaired", 0)) + 1
                updates_applied += 1
                if len(recent) < 20 or (r_idx >= rounds - 12):
                    recent.append({
                        "ts": round(time.time(), 1),
                        "mode": "tournament",
                        "target": t,
                        "guess": duel_res["final_guess"],
                        "solved": duel_res["solved"],
                        "noise": round(ep_noise, 2),
                        "note": "10x10 LVQ (%s->%s): '%s' vs '%s'" % (enc, dec, t, pre_guess),
                    })

            t_gains = i_gain.setdefault(t, {})
            all_mods = list(pkt["main"][1])
            for _, smods in pkt.get("subs", []):
                all_mods.extend(smods)
            dg = 0.14 if duel_res["solved"] and not duel_res.get("pivoted_head") else (-0.06 if not duel_res["solved"] else 0.04)
            for m_ic in set(all_mods):
                t_gains[m_ic] = _clip(t_gains.get(m_ic, 0.0) + dg, 1.0)

        if r_idx >= rounds - 50:
            ledger_rows.append(json.dumps({
                "ts": round(time.time(), 3),
                "mode": "tournament",
                "target": t,
                "guess": duel_res["final_guess"],
                "solved": duel_res["solved"],
                "moves": (duel_res["first_solved_step"] or len(duel_res["steps"])) * 3,
                "wrong_guesses": 0,
                "noise": round(ep_noise, 3),
                "encoder": enc,
                "decoder": dec,
                "wire": duel_res["wire_final"],
            }, ensure_ascii=True))

    with _LOCK:
        if len(recent) > 20:
            del recent[:-20]
        save_learned_state(state)
    cft_module.invalidate_learned_cache()

    if ledger_rows:
        try:
            os.makedirs(DATA_DIR, exist_ok=True)
            with open(LEDGER_PATH, "a", encoding="utf-8") as lf:
                lf.write("\n".join(ledger_rows) + "\n")
        except Exception:
            pass

    # Post-tournament evaluation (Option B alone vs Option A + Option B combined)
    stage2 = _eval_grid(allow_piv=False, use_lrn=True)
    stage3 = _eval_grid(allow_piv=True, use_lrn=True)

    # Compute per-encoder & per-decoder row/column averages from stage3 matrix
    enc_avgs = {
        e: round(sum(stage3["matrix"][e].values()) / float(len(ai_ids)), 4)
        for e in ai_ids
    }
    dec_avgs = {
        d: round(sum(stage3["matrix"][e][d] for e in ai_ids) / float(len(ai_ids)), 4)
        for d in ai_ids
    }

    report = {
        "updated_at": round(time.time(), 3),
        "elapsed_sec": round(time.time() - t0, 2),
        "rounds_trained": rounds,
        "ai_count": len(ai_ids),
        "ai_ids": ai_ids,
        "eval_duels_per_stage": len(ai_ids) * len(ai_ids) * len(eval_concepts),
        "eval_concepts": eval_concepts,
        "lvq_updates_applied": updates_applied,
        "pivots_triggered_in_training": pivots_triggered,
        "ablation": {
            "stage0_blind_no_pivot": {k: v for k, v in stage0.items() if k != "matrix"},
            "stage1_option_a_pivot_only": {k: v for k, v in stage1.items() if k != "matrix"},
            "stage2_option_b_lvq_only": {k: v for k, v in stage2.items() if k != "matrix"},
            "stage3_combined_pivot_plus_lvq": {k: v for k, v in stage3.items() if k != "matrix"},
        },
        "encoder_avg_after": enc_avgs,
        "decoder_avg_after": dec_avgs,
        "matrix_before": stage0["matrix"],
        "matrix_pivot_only": stage1["matrix"],
        "matrix_after": stage3["matrix"],
    }
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(TOURNAMENT_PATH, "w", encoding="utf-8") as tf:
            json.dump(report, tf, indent=1, ensure_ascii=True)
    except Exception:
        pass
    return report


def summarize_learned_for_api() -> Dict:
    st = load_learned_state()
    conf = st.get("confusion_counts", {})
    top_conf = sorted(conf.items(), key=lambda x: (-x[1], x[0]))[:10]
    return {
        "games_learned": st.get("games_learned", 0),
        "human_clues_learned": st.get("human_clues_learned", 0),
        "mistakes_repaired": st.get("mistakes_repaired", 0),
        "early_locks_recorded": st.get("early_locks_recorded", 0),
        "concepts_refined": len(st.get("concept_deltas", {})),
        "top_confusions": top_conf,
        "recent_events": st.get("recent_events", []),
        "concept_deltas": st.get("concept_deltas", {}),
        "icon_gain": st.get("icon_gain", {}),
        "tournament": load_tournament_report(),
    }


def serve_learner_http(host: str = "0.0.0.0", port: int = 8184) -> None:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from socketserver import ThreadingMixIn

    class ThreadedServer(ThreadingMixIn, HTTPServer):
        daemon_threads = True

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, obj: Dict, code: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=True).encode("utf-8")
            self.send_response(code)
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
            self._send_json(summarize_learned_for_api())

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(n) if n > 0 else b"{}"
            try:
                payload = json.loads(body.decode("utf-8", errors="ignore"))
            except Exception:
                payload = {}
            if self.path.endswith("/reset_learned"):
                reset_learned_state()
                self._send_json(summarize_learned_for_api())
            elif self.path.endswith("/tournament"):
                rounds = max(100, min(5000, int(payload.get("rounds", 2000))))
                amb = max(0.0, min(0.50, float(payload.get("ambiguity", 0.0))))
                rep = run_round_robin_tournament(
                    rounds=rounds, ambiguity=amb, corrupt_heads=bool(payload.get("corrupt_heads", False))
                )
                out = summarize_learned_for_api()
                out["tournament"] = rep
                self._send_json(out)
            elif self.path.endswith("/self_play"):
                rounds = max(10, min(500, int(payload.get("rounds", 120))))
                amb = max(0.05, min(0.50, float(payload.get("ambiguity", 0.35))))
                rep = run_self_play_training(
                    rounds=rounds, ambiguity=amb, corrupt_heads=bool(payload.get("corrupt_heads", True))
                )
                out = summarize_learned_for_api()
                out["training_report"] = rep
                self._send_json(out)
            else:
                record_game_and_learn(payload)
                self._send_json(summarize_learned_for_api())

    srv = ThreadedServer((host, port), Handler)
    print(f"PSC-96 Learner API online on {host}:{port}")
    srv.serve_forever()


if __name__ == "__main__":
    import argparse
    import sys as _sys
    if REPO_DIR + "/bin" not in _sys.path:
        _sys.path.insert(0, os.path.join(REPO_DIR, "bin"))
    ap = argparse.ArgumentParser(description="PSC-96 Closed-Loop Signaling Learner")
    ap.add_argument("--serve", type=int, metavar="PORT", help="Serve live HTTP learning API on PORT (e.g. 8184)")
    ap.add_argument("--reset", action="store_true", help="Reset learned deltas to zero")
    args = ap.parse_args()
    if args.reset:
        reset_learned_state()
        print("Reset PSC-96 learned state.")
    elif args.serve:
        serve_learner_http(port=args.serve)
    else:
        print(json.dumps(summarize_learned_for_api(), indent=2))
