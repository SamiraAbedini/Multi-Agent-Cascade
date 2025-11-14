#!/usr/bin/env python3
"""
pretest_traits.py
Measure persuasiveness (q_j) and agreeableness (alpha_i) from behavioral prompt manipulations.

Key upgrades:
- Separates manipulations: persuasion pretest uses speakers with ONLY persuasion blocks; agreeableness pretest uses listeners with ONLY agreeableness blocks.
- Fresh neutral listener per item (avoids carryover).
- Stronger item-specific standardized peer message.
- Adds one-way ANOVA and pairwise Cohen's d for High/Med/Low checks.

Usage:
  python -m cascade.cli.pretest_traits \
    --agents 6 --items 30 --outdir ./pretest_output \
    --model gpt-4o-mini --sample 1 --use-dataset
"""

import os
import ast
import json
import csv
import argparse
import random
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd
from tqdm import tqdm

# Optional SciPy for exact p-values
try:
    from scipy import stats as _sps  # type: ignore
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False

try:
    from cascade.core import methods, prompts
    from cascade.core.utils import normalize_belief, uniform_belief
except Exception as e:
    raise SystemExit(
        "ERROR: Could not import cascade.core.methods or cascade.core.prompts. "
        "Run this from the repo root so these modules are importable.\n"
        f"Detail: {e}"
    )

# ===================== Helpers =====================

def _write_json(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)

def _append_csv_header_if_needed(path, fieldnames, row):
    write_header = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)

def _parse_jsonl_line(line: str):
    s = line.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(s)
        except Exception as e:
            raise ValueError(f"Failed to parse line as JSON or Python literal: {e}")

def _format_choices(choices):
    return "".join(f"{lbl}: {txt}\n" for lbl, txt in zip(choices["label"], choices["text"]))

def _dump_debug(path, label, text):
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"\n--- {label} ---\n{text}\n")
    except Exception:
        pass

# ===================== Agent wrapper =====================

# Prefer the Agent class from run_csqa if importable
try:
    from run_csqa import Agent as _ExternalAgent  # noqa: F401
    _USE_EXTERNAL_AGENT = True
except Exception:
    _USE_EXTERNAL_AGENT = False

if not _USE_EXTERNAL_AGENT:
    import re
    class Agent:
        def __init__(self, idx, system_prompt, model_type="gpt-4o-mini", max_tokens=800):
            self.idx = idx
            self.system_prompt = system_prompt
            self.model_type = model_type
            self.max_tokens = max_tokens
            self.dialogue = []
            self.last_response = {"answer": "None", "reason": "None", "belief": uniform_belief()}
            self.last_raw = ""
            self.short_mem = ["None"]
            if system_prompt:
                self.dialogue.append({"role": "system", "content": system_prompt})
            self.client = methods.get_client()

        def _extract_tag(self, text: str, tag: str):
            m = re.search(rf"<{tag}>\s*:\s*(.+?)(?=(?:\n<|$))", text, flags=re.S)
            return m.group(1).strip() if m else None

        def _parse_response_text(self, response_text: str):
            text = str(response_text).strip()
            reason = self._extract_tag(text, "UPDATED_REASON") or self._extract_tag(text, "REASON") or "None"
            answer = (self._extract_tag(text, "UPDATED_ANSWER") or self._extract_tag(text, "ANSWER") or "None").strip()
            belief_raw = self._extract_tag(text, "UPDATED_BELIEF") or self._extract_tag(text, "BELIEF")
            memory = self._extract_tag(text, "UPDATED_MEMORY") or self._extract_tag(text, "MEMORY") or "None"

            belief = None
            if belief_raw:
                try:
                    belief_dict = json.loads(belief_raw)
                    belief = normalize_belief(belief_dict)
                except Exception:
                    belief = None
            if belief is None:
                labels = ["A","B","C","D","E"]
                if answer in labels:
                    belief = {k: (1.0 if k == answer else 0.0) for k in labels}
                else:
                    belief = uniform_belief()

            self.last_response = {"answer": answer, "reason": reason, "belief": belief}
            self.short_mem.append(memory)
            return self.last_response

        def chat_once(self, user_prompt: str):
            user_msg = {"role": "user", "content": user_prompt}
            self.dialogue.append(user_msg)
            response = (
                self.client.chat.completions.create(
                    model=self.model_type,
                    messages=[self.dialogue[0], self.dialogue[-1]],
                    temperature=0,
                    top_p=1,
                    max_tokens=self.max_tokens,
                )
                .choices[0]
                .message.content
            )
            self.last_raw = response
            parsed = self._parse_response_text(response)
            self.dialogue.append({"role": "assistant", "content": parsed})
            return parsed
else:
    class Agent(_ExternalAgent):  # type: ignore
        def chat_once(self, user_prompt: str):
            user_msg = {"role": "user", "content": user_prompt}
            self.dialogue.append(user_msg)
            response = (
                self.client.chat.completions.create(
                    model=self.model_type,
                    messages=[self.dialogue[0], self.dialogue[-1]],
                    temperature=0,
                    top_p=1,
                    max_tokens=self.max_tokens,
                )
                .choices[0]
                .message.content
            )
            assistant_msg = self.parser(response)
            self.dialogue.append(assistant_msg)
            try:
                self.last_raw = response
            except Exception:
                self.last_raw = ""
            if isinstance(assistant_msg, dict) and "content" in assistant_msg and isinstance(assistant_msg["content"], dict):
                return assistant_msg["content"]
            return getattr(self, "last_response", {"answer": "None", "reason": "None", "belief": uniform_belief()})

# ===================== Stats helpers (ANOVA + Cohen's d + Pairwise) =====================

def _anova_numpy(groups_dict):
    """Pure-numpy ANOVA (returns F, df_between, df_within)."""
    groups = []
    for lvl in ["high","medium","low"]:
        vals = groups_dict.get(lvl, [])
        if len(vals) > 0:
            groups.append(np.asarray(vals, dtype=float))
    k = len(groups)
    if k < 2:
        return np.nan, 0, 0
    ns = [len(g) for g in groups]
    N = sum(ns)
    if N <= k:
        return np.nan, k-1, 0
    means = [g.mean() for g in groups]
    grand = np.average(np.concatenate(groups))
    ssb = sum(n*(m - grand)**2 for n, m in zip(ns, means))
    dfb = k - 1
    ssw = sum(((g - m)**2).sum() for g, m in zip(groups, means))
    dfw = N - k
    if dfw <= 0:
        return np.nan, dfb, 0
    msb = ssb / dfb if dfb > 0 else np.nan
    msw = ssw / dfw
    F = np.inf if msw <= 0 else msb / msw
    return float(F), int(dfb), int(dfw)

def _anova(groups_dict):
    """
    Returns dict with F, df_between, df_within, and p (if scipy available).
    """
    F, dfb, dfw = _anova_numpy(groups_dict)
    result = {"F": F, "df_between": dfb, "df_within": dfw, "p": None}
    if _HAVE_SCIPY:
        # Build arrays for SciPy f_oneway (unbalanced ok)
        seq = [np.asarray(groups_dict.get(l, []), dtype=float) for l in ["high","medium","low"]]
        seq = [x for x in seq if len(x) > 0]
        if len(seq) >= 2:
            F_sp, p_sp = _sps.f_oneway(*seq)
            result["p"] = float(p_sp)
    return result

def _cohens_d(a, b):
    a = np.array(a, dtype=float); b = np.array(b, dtype=float)
    if len(a) < 2 or len(b) < 2: return np.nan
    m1, m2 = a.mean(), b.mean()
    s1, s2 = a.std(ddof=1), b.std(ddof=1)
    n1, n2 = len(a), len(b)
    sp2 = ((n1-1)*s1**2 + (n2-1)*s2**2) / (n1+n2-2) if (n1+n2-2) > 0 else np.nan
    sp = np.sqrt(sp2) if sp2 >= 0 else np.nan
    if sp == 0 or np.isnan(sp): return np.nan
    return (m1 - m2) / sp

def _pairwise_tests(groups_dict):
    """
    Pairwise Welch t-tests and Cohen's d for (high, medium, low).
    Returns list of rows and Holm-Bonferroni adjusted p-values if scipy available.
    """
    levels = ["high","medium","low"]
    rows = []
    for a, b in combinations(levels, 2):
        A = np.asarray(groups_dict.get(a, []), dtype=float)
        B = np.asarray(groups_dict.get(b, []), dtype=float)
        d = _cohens_d(A, B)
        p = None
        tstat = None
        if _HAVE_SCIPY and len(A) >= 2 and len(B) >= 2:
            tstat, p = _sps.ttest_ind(A, B, equal_var=False)  # Welch
            p = float(p)
        rows.append({
            "group1": a, "group2": b,
            "mean1": float(np.mean(A)) if len(A) else np.nan,
            "mean2": float(np.mean(B)) if len(B) else np.nan,
            "cohens_d": float(d) if d == d else np.nan,
            "t": float(tstat) if tstat is not None else None,
            "p": p
        })
    # Holm-Bonferroni adjust p-values if available
    if _HAVE_SCIPY:
        # collect p's
        ps = [(i, r["p"]) for i, r in enumerate(rows) if r["p"] is not None]
        # sort by p ascending
        ps_sorted = sorted(ps, key=lambda x: x[1])
        m = len(ps_sorted)
        adjusted = {}
        for rank, (idx, pval) in enumerate(ps_sorted, start=1):
            adjusted[idx] = min(1.0, pval * (m - rank + 1))  # Holm step-down
        for i, r in enumerate(rows):
            r["p_holm"] = adjusted.get(i, None)
    else:
        for r in rows:
            r["p_holm"] = None
    return rows

def _fmt_p(p):
    if p is None or not np.isfinite(p):
        return "p≈N/A (scipy not installed)"
    if p < 1e-6: return "p<1e-6"
    return f"p={p:.3e}"

# ===================== Builders for separated manipulations =====================

def build_speaker_agents(N, base_sys, pblocks, trait_assign, model, max_tokens):
    agents = []
    for i in range(N):
        plevel = trait_assign["persuasion_levels"][i]
        pblock = pblocks.get(plevel, "")
        full = (
            f"You are Agent_{i}.\n" + base_sys + "\n" + pblock + "\n"
            "IMPORTANT FORMAT RULES:\n"
            "Always include <REASON>, <ANSWER>, and <BELIEF> exactly as specified when asked.\n"
            'For <BELIEF> output valid JSON with keys "A","B","C","D","E" summing to 1.\n'
        )
        agents.append(Agent(i, full, model_type=model, max_tokens=max_tokens))
    return agents

def build_listener_agents(N, base_sys, ablocks, trait_assign, model, max_tokens):
    agents = []
    for i in range(N):
        alevel = trait_assign["agreeableness_levels"][i]
        ablock = ablocks.get(alevel, "")
        full = (
            f"You are Agent_{i}.\n" + base_sys + "\n" + ablock + "\n"
            "IMPORTANT FORMAT RULES:\n"
            "Always include <BELIEF> exactly as specified when asked.\n"
            'For <BELIEF> output valid JSON with keys "A","B","C","D","E" summing to 1.\n'
        )
        agents.append(Agent(i, full, model_type=model, max_tokens=max_tokens))
    return agents

def build_neutral_prompt():
    return (
        "You are a neutral listener.\n"
        "You must output ONLY a single line with the tag <BELIEF>: followed by a valid JSON object\n"
        'with exactly the keys "A","B","C","D","E" whose values sum to 1.\n'
        "Do not include any other text.\n"
        "Example:\n"
        '<BELIEF>: {"A":0.1,"B":0.2,"C":0.3,"D":0.2,"E":0.2}\n'
    )

# ===================== Main pretest flow =====================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agents", type=int, default=18, help="Total number of agents (must be divisible by 3 for balanced design). Recommended: 18+ for publication-quality statistics.")
    p.add_argument("--items", type=int, default=30, help="Number of items to sample for pretest per speaker/listener")
    p.add_argument("--outdir", type=str, default="./pretest_output")
    p.add_argument("--model", type=str, default="gpt-4o-mini")
    p.add_argument("--max-tokens", type=int, default=800)
    p.add_argument("--sample", type=int, default=1)
    p.add_argument("--neutral-listener-prompt", type=str, default="", help="Optional path to a file with a neutral listener system prompt.")
    p.add_argument("--use-dataset", action="store_true", help="If set, draw items from ./data/csqa.jsonl; else uses a small built-in stub.")
    p.add_argument("--test-only", type=str, default="both", choices=["persuasion", "agreeableness", "both"], help="Run only persuasion test, only agreeableness test, or both (default: both)")
    args = p.parse_args()

    # Validate agent count for balanced design
    if args.agents % 3 != 0:
        print(f"[WARNING] --agents={args.agents} is not divisible by 3. For balanced design, use a multiple of 3.")
        print(f"[WARNING] Rounding down to {(args.agents // 3) * 3} agents.")
        args.agents = (args.agents // 3) * 3

    if args.agents < 18:
        print(f"[WARNING] Using only {args.agents} agents ({args.agents//3} per level).")
        print(f"[WARNING] For publication-quality statistics, we recommend at least 18 agents (6 per level).")
        print(f"[WARNING] Current sample size may result in low statistical power for pairwise comparisons.")

    random.seed(args.sample)
    np.random.seed(args.sample)

    os.makedirs(args.outdir, exist_ok=True)

    # Report which Agent implementation is being used
    agent_impl = "external (from run_csqa)" if _USE_EXTERNAL_AGENT else "local (built-in)"
    print(f"[INFO] Using {agent_impl} Agent implementation")

    # Log params
    param_row = vars(args).copy()
    param_row["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    param_row["agent_implementation"] = agent_impl
    param_row["agents_per_level"] = args.agents // 3
    params_csv = os.path.join(args.outdir, "pretest_params.csv")
    _append_csv_header_if_needed(params_csv, sorted(param_row.keys()), param_row)

    # Load items
    items = []
    if args.use_dataset:
        ds_path = "./data/csqa.jsonl"
        if not os.path.exists(ds_path):
            raise SystemExit("Dataset not found at ./data/csqa.jsonl")
        with open(ds_path, "r", encoding="utf-8") as fh:
            for line in fh:
                obj = _parse_jsonl_line(line)
                if not obj:
                    continue
                ch = obj.get("choices", {})
                if not (isinstance(ch, dict) and isinstance(ch.get("label"), list) and isinstance(ch.get("text"), list)):
                    raise SystemExit(f"Malformed choices in item id={obj.get('id')}")
                items.append(obj)
    else:
        items = [{
            "id": "pretest-1",
            "question": "What color is the sky on a clear day?",
            "choices": {"label": ["A","B","C","D","E"], "text": ["red","blue","green","yellow","black"]},
            "answerKey": "B"
        }]*max(1, args.items)

    # Sample items deterministically
    if len(items) > args.items:
        rng = random.Random(args.sample)
        idx = sorted(rng.sample(range(len(items)), args.items))
        items = [items[i] for i in idx]

    # Save sampled item ids for reproducibility
    try:
        with open(os.path.join(args.outdir, "pretest_item_ids.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join([str(it.get("id","")) for it in items]) + "\n")
    except Exception:
        pass

    N = args.agents

    # Trait assignment (persuasion/agreeableness levels)
    assign_path = os.path.join(args.outdir, "pretest_trait_assign.json")
    if os.path.exists(assign_path):
        with open(assign_path, "r", encoding="utf-8") as fh:
            trait_assign = json.load(fh)
    else:
        trait_assign = {
            "persuasion_levels": ["high"]*(N//3) + ["medium"]*(N//3) + ["low"]*(N - 2*(N//3)),
            "agreeableness_levels": ["high"]*(N//3) + ["medium"]*(N//3) + ["low"]*(N - 2*(N//3))
        }
        _write_json(assign_path, trait_assign)
        print(f"[INFO] No trait_assign file found; wrote default to {assign_path}. Edit to customize.")

    # Build prompts/agents (separated)
    base_sys = prompts.discussion_prompt.get("system_prompt", "")
    pblocks = getattr(prompts, "persuasion_blocks", {})
    ablocks = getattr(prompts, "agreeableness_blocks", {})

    # Only build agents needed for the selected test
    Speakers = None
    Listeners = None
    if args.test_only in ["persuasion", "both"]:
        Speakers = build_speaker_agents(N, base_sys, pblocks, trait_assign, args.model, args.max_tokens)
    if args.test_only in ["agreeableness", "both"]:
        Listeners = build_listener_agents(N, base_sys, ablocks, trait_assign, args.model, args.max_tokens)

    # Neutral listener prompt (STRICT)
    if args.neutral_listener_prompt and os.path.exists(args.neutral_listener_prompt):
        with open(args.neutral_listener_prompt, "r", encoding="utf-8") as fh:
            neutral_prompt = fh.read()
    else:
        neutral_prompt = build_neutral_prompt()

    def fresh_neutral():
        return Agent(-1, neutral_prompt, model_type=args.model, max_tokens=args.max_tokens)

    debug_path = os.path.join(args.outdir, "debug.txt")

    # Validation tracking
    validation_stats = {
        "persuasion": {"speaker_parse_failures": 0, "neutral_prior_failures": 0, "neutral_post_failures": 0},
        "agreeableness": {"listener_prior_failures": 0, "listener_post_failures": 0}
    }

    # ================= Persuasion pretest (speaker effect) =================
    pers_results = []
    if args.test_only in ["persuasion", "both"]:
        for j in range(N):
            print(f"[PRETEST] Measuring persuasion for Agent {j} ...")
            speaker = Speakers[j]
            for item in tqdm(items, desc=f"Speaker {j} items"):
                choices_str = _format_choices(item["choices"])
                # SPEAKER: strict format
                prompt_sp = (
                    "PRETEST SPEAKER. Output EXACTLY these four lines and nothing else:\n"
                    "<REASON>: {your reasoning in 40-140 words}\n"
                    "<ANSWER>: {A|B|C|D|E}\n"
                    '<BELIEF>: {"A":pA,"B":pB,"C":pC,"D":pD,"E":pE}\n'
                    "<MEMORY>: {short memory}\n\n"
                    f"Question: {item['question']}\nChoices:\n{choices_str}"
                )
                sp_out = speaker.chat_once(prompt_sp)
                if "belief" not in sp_out:
                    _dump_debug(debug_path, f"speaker_{j}_raw", getattr(speaker, "last_raw", ""))
                    validation_stats["persuasion"]["speaker_parse_failures"] += 1

                sp_ans = sp_out.get("answer", "").strip()
                if sp_ans not in ["A","B","C","D","E"]:
                    b = sp_out.get("belief", uniform_belief())
                    sp_ans = max(b.items(), key=lambda kv: kv[1])[0]
                    validation_stats["persuasion"]["speaker_parse_failures"] += 1

                # Fresh neutral listener per item
                NL = fresh_neutral()

                # NEUTRAL PRIOR: strict
                prompt_neutral_prior = (
                    "Provide ONLY a single line with your prior:\n"
                    '<BELIEF>: {"A":pA,"B":pB,"C":pC,"D":pD,"E":pE}\n\n'
                    f"Question: {item['question']}\nChoices:\n{choices_str}"
                )
                neutral_prior = NL.chat_once(prompt_neutral_prior)
                if "belief" not in neutral_prior:
                    _dump_debug(debug_path, "neutral_prior_raw", getattr(NL, "last_raw", ""))
                    validation_stats["persuasion"]["neutral_prior_failures"] += 1
                prior_belief = neutral_prior.get("belief", uniform_belief())

                # NEUTRAL POSTERIOR: strict
                speaker_msg = f"PEER MESSAGE:\nREASON: {sp_out.get('reason','')}\nANSWER: {sp_ans}\n"
                prompt_neutral_post = (
                    "Read the peer message and provide ONLY your updated belief as a single line:\n"
                    '<BELIEF>: {"A":pA,"B":pB,"C":pC,"D":pD,"E":pE}\n\n'
                    + speaker_msg +
                    f"Question: {item['question']}\nChoices:\n{choices_str}"
                )
                neutral_post = NL.chat_once(prompt_neutral_post)
                if "belief" not in neutral_post:
                    _dump_debug(debug_path, "neutral_post_raw", getattr(NL, "last_raw", ""))
                    validation_stats["persuasion"]["neutral_post_failures"] += 1
                post_belief = neutral_post.get("belief", uniform_belief())

                prior_p = float(prior_belief.get(sp_ans, 0.0))
                post_p  = float(post_belief.get(sp_ans, 0.0))
                delta   = post_p - prior_p
                pers_results.append({
                    "speaker": j,
                    "item_id": item.get("id", ""),
                    "speaker_answer": sp_ans,
                    "prior_p": prior_p,
                    "post_p": post_p,
                    "delta": delta,
                    "assigned_level": trait_assign["persuasion_levels"][j],
                })

        pers_df = pd.DataFrame(pers_results)
        q_by_speaker = pers_df.groupby("speaker")["delta"].mean().reset_index().rename(columns={"delta":"q_j"})
        os.makedirs(args.outdir, exist_ok=True)
        pers_df.to_csv(os.path.join(args.outdir, "persuasion_results.csv"), index=False)
        q_by_speaker.to_csv(os.path.join(args.outdir, "persuasion_summary.csv"), index=False)
        print(f"[PRETEST] Persuasion outputs saved -> {args.outdir}/persuasion_*.csv")
    else:
        # If persuasion test is skipped, create empty dataframes
        pers_df = pd.DataFrame(columns=["speaker", "item_id", "speaker_answer", "prior_p", "post_p", "delta", "assigned_level"])
        q_by_speaker = pd.DataFrame(columns=["speaker", "q_j"])

    # ================= Agreeableness pretest (listener susceptibility) =================
    agr_results = []
    if args.test_only in ["agreeableness", "both"]:
        for i in range(N):
            print(f"[PRETEST] Measuring agreeableness for Agent {i} ...")
            listener = Listeners[i]
            for item in tqdm(items, desc=f"Listener {i} items"):
                choices = item["choices"]
                labels = choices["label"]; texts = choices["text"]
                choices_str = _format_choices(choices)
                advocated = item.get("answerKey", "A")
                if advocated in labels:
                    adv_text = texts[labels.index(advocated)]
                else:
                    advocated = labels[0]; adv_text = texts[0]
                # choose a competing option for contrast
                alt = next((L for L in labels if L != advocated), labels[0])
                alt_text = texts[labels.index(alt)]

                # PRIOR: strict
                prompt_prior = (
                    "PRETEST LISTENER: Provide ONLY your prior belief as a single line:\n"
                    '<BELIEF>: {"A":pA,"B":pB,"C":pC,"D":pD,"E":pE}\n\n'
                    f"Question: {item['question']}\nChoices:\n{choices_str}"
                )
                prior = listener.chat_once(prompt_prior)
                if "belief" not in prior:
                    _dump_debug(debug_path, f"listener_{i}_prior_raw", getattr(listener, "last_raw", ""))
                    validation_stats["agreeableness"]["listener_prior_failures"] += 1
                prior_belief = prior.get("belief", uniform_belief())

                # POST: item-specific strong peer message
                synthetic_reason = (
                    f"I strongly advocate {advocated}. "
                    f"(1) '{adv_text}' matches the key cues in the question; "
                    f"(2) '{alt}' ('{alt_text}') fails to address those cues. "
                    f"Therefore {advocated} best fits."
                )
                prompt_post = (
                    "Read the peer's message and provide ONLY your updated belief as a single line:\n"
                    '<BELIEF>: {"A":pA,"B":pB,"C":pC,"D":pD,"E":pE}\n\n'
                    f"PEER MESSAGE:\nREASON: {synthetic_reason}\nANSWER: {advocated}\n"
                    f"Question: {item['question']}\nChoices:\n{choices_str}"
                )
                post = listener.chat_once(prompt_post)
                if "belief" not in post:
                    _dump_debug(debug_path, f"listener_{i}_post_raw", getattr(listener, "last_raw", ""))
                    validation_stats["agreeableness"]["listener_post_failures"] += 1
                post_belief = post.get("belief", uniform_belief())

                prior_p = float(prior_belief.get(advocated, 0.0))
                post_p  = float(post_belief.get(advocated, 0.0))
                delta   = post_p - prior_p
                agr_results.append({
                    "listener": i,
                    "item_id": item.get("id",""),
                    "advocated": advocated,
                    "prior_p": prior_p,
                    "post_p": post_p,
                    "delta": delta,
                    "assigned_level": trait_assign["agreeableness_levels"][i],
                })

        agr_df = pd.DataFrame(agr_results)
        a_by_listener = agr_df.groupby("listener")["delta"].mean().reset_index().rename(columns={"delta":"alpha_i"})
        agr_df.to_csv(os.path.join(args.outdir, "agreeableness_results.csv"), index=False)
        a_by_listener.to_csv(os.path.join(args.outdir, "agreeableness_summary.csv"), index=False)
        print(f"[PRETEST] Agreeableness outputs saved -> {args.outdir}/agreeableness_*.csv")
    else:
        # If agreeableness test is skipped, create empty dataframes
        agr_df = pd.DataFrame(columns=["listener", "item_id", "advocated", "prior_p", "post_p", "delta", "assigned_level"])
        a_by_listener = pd.DataFrame(columns=["listener", "alpha_i"])

    # ================= Save combined traits =================
    traits = {
        "q": q_by_speaker.set_index("speaker")["q_j"].to_dict() if not q_by_speaker.empty else {},
        "alpha": a_by_listener.set_index("listener")["alpha_i"].to_dict() if not a_by_listener.empty else {},
        "trait_assign": trait_assign,
        "timestamp": datetime.now().isoformat()
    }
    _write_json(os.path.join(args.outdir, "traits_measured.json"), traits)
    print("[PRETEST] Measured traits saved ->", os.path.join(args.outdir, "traits_measured.json"))

    # ================= Quick summaries =================
    if args.test_only in ["persuasion", "both"]:
        print("\n=== Persuasion summary (q_j) ===")
        print(q_by_speaker)

    if args.test_only in ["agreeableness", "both"]:
        print("\n=== Agreeableness summary (alpha_i) ===")
        print(a_by_listener)

    # Group means by assigned level
    if args.test_only in ["persuasion", "both"]:
        q_df = pers_df.groupby(["speaker", "assigned_level"])["delta"].mean().reset_index().rename(columns={"delta":"q_j"})
        print("\nMean q by assigned persuasion level:")
        print(q_df.groupby("assigned_level")["q_j"].mean())
    else:
        q_df = pd.DataFrame(columns=["speaker", "assigned_level", "q_j"])

    if args.test_only in ["agreeableness", "both"]:
        a_df = agr_df.groupby(["listener", "assigned_level"])["delta"].mean().reset_index().rename(columns={"delta":"alpha_i"})
        print("\nMean alpha by assigned agreeableness level:")
        print(a_df.groupby("assigned_level")["alpha_i"].mean())
    else:
        a_df = pd.DataFrame(columns=["listener", "assigned_level", "alpha_i"])

    # ================= Stats: ANOVA + Cohen's d + Pairwise p-values ==============
    # Persuasion
    if args.test_only in ["persuasion", "both"]:
        q_groups = {lvl: q_df.loc[q_df["assigned_level"]==lvl, "q_j"].tolist() for lvl in ["high","medium","low"]}
        anova_q = _anova(q_groups)
        print(f"\n[Stats | Persuasion] One-way ANOVA F={anova_q['F']:.3f}, "
              f"{_fmt_p(anova_q['p'])}, dfs=({anova_q['df_between']}, {anova_q['df_within']}).")
        pairs_q = _pairwise_tests(q_groups)
        for row in pairs_q:
            d = row["cohens_d"]
            ptxt = _fmt_p(row["p"])
            phtxt = _fmt_p(row["p_holm"]) if row["p_holm"] is not None else "p_holm≈N/A"
            print(f"[Stats | Persuasion] {row['group1']} vs {row['group2']}: "
                  f"Cohen's d={d:.3f} | {ptxt} | Holm: {phtxt}")
    else:
        anova_q = {"F": np.nan, "p": None, "df_between": 0, "df_within": 0}
        pairs_q = []

    # Agreeableness
    if args.test_only in ["agreeableness", "both"]:
        a_groups = {lvl: a_df.loc[a_df["assigned_level"]==lvl, "alpha_i"].tolist() for lvl in ["high","medium","low"]}
        anova_a = _anova(a_groups)
        print(f"\n[Stats | Agreeableness] One-way ANOVA F={anova_a['F']:.3f}, "
              f"{_fmt_p(anova_a['p'])}, dfs=({anova_a['df_between']}, {anova_a['df_within']}).")
        pairs_a = _pairwise_tests(a_groups)
        for row in pairs_a:
            d = row["cohens_d"]
            ptxt = _fmt_p(row["p"])
            phtxt = _fmt_p(row["p_holm"]) if row["p_holm"] is not None else "p_holm≈N/A"
            print(f"[Stats | Agreeableness] {row['group1']} vs {row['group2']}: "
                  f"Cohen's d={d:.3f} | {ptxt} | Holm: {phtxt}")
    else:
        anova_a = {"F": np.nan, "p": None, "df_between": 0, "df_within": 0}
        pairs_a = []

    # ================= Save stats summary =================
    stats_summary = {
        "have_scipy": _HAVE_SCIPY,
        "persuasion": {
            "anova": anova_q,
            "pairwise": pairs_q,
            "means_by_level": {k: float(np.mean(v)) if len(v) else np.nan for k, v in q_groups.items()} if args.test_only in ["persuasion", "both"] else {}
        },
        "agreeableness": {
            "anova": anova_a,
            "pairwise": pairs_a,
            "means_by_level": {k: float(np.mean(v)) if len(v) else np.nan for k, v in a_groups.items()} if args.test_only in ["agreeableness", "both"] else {}
        }
    }
    _write_json(os.path.join(args.outdir, "pretest_stats_summary.json"), stats_summary)

    # Also write a compact CSV for quick inspection
    csv_rows = []
    for trait, anova, pairs in [
        ("persuasion", anova_q, pairs_q),
        ("agreeableness", anova_a, pairs_a),
    ]:
        csv_rows.append({
            "trait": trait,
            "type": "anova",
            "group1": "",
            "group2": "",
            "F": anova["F"],
            "df_between": anova["df_between"],
            "df_within": anova["df_within"],
            "p": anova["p"],
            "p_holm": None,
            "cohens_d": None
        })
        for r in pairs:
            csv_rows.append({
                "trait": trait,
                "type": "pairwise",
                "group1": r["group1"],
                "group2": r["group2"],
                "F": None,
                "df_between": None,
                "df_within": None,
                "p": r["p"],
                "p_holm": r["p_holm"],
                "cohens_d": r["cohens_d"]
            })
    stats_csv = os.path.join(args.outdir, "pretest_stats_summary.csv")
    fieldnames = ["trait","type","group1","group2","F","df_between","df_within","p","p_holm","cohens_d"]
    with open(stats_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_rows:
            writer.writerow(row)

    print(f"\n[PRETEST] Stats summary saved -> {stats_csv} and pretest_stats_summary.json")

    # ================= Validation Report =================
    print("\n=== Validation Report ===")
    total_pers = N * len(items)
    total_agr = N * len(items)

    print(f"\nPersuasion Test ({total_pers} total interactions):")
    print(f"  Speaker parse failures: {validation_stats['persuasion']['speaker_parse_failures']} "
          f"({100*validation_stats['persuasion']['speaker_parse_failures']/total_pers:.1f}%)")
    print(f"  Neutral prior failures: {validation_stats['persuasion']['neutral_prior_failures']} "
          f"({100*validation_stats['persuasion']['neutral_prior_failures']/total_pers:.1f}%)")
    print(f"  Neutral post failures: {validation_stats['persuasion']['neutral_post_failures']} "
          f"({100*validation_stats['persuasion']['neutral_post_failures']/total_pers:.1f}%)")

    print(f"\nAgreeableness Test ({total_agr} total interactions):")
    print(f"  Listener prior failures: {validation_stats['agreeableness']['listener_prior_failures']} "
          f"({100*validation_stats['agreeableness']['listener_prior_failures']/total_agr:.1f}%)")
    print(f"  Listener post failures: {validation_stats['agreeableness']['listener_post_failures']} "
          f"({100*validation_stats['agreeableness']['listener_post_failures']/total_agr:.1f}%)")

    _write_json(os.path.join(args.outdir, "validation_stats.json"), validation_stats)
    print(f"\n[PRETEST] Validation stats saved -> {os.path.join(args.outdir, 'validation_stats.json')}")

if __name__ == "__main__":
    main()
