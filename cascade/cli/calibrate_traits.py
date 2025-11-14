#!/usr/bin/env python3
from ast import pattern
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path

# ======== CONFIG ========
REPO_ROOT = Path(__file__).resolve().parent  # adjust if needed
PROMPTS_PATH = REPO_ROOT / "cascade" / "core" / "prompts.py"
BACKUP_PATH  = REPO_ROOT / "cascade" / "core" / "prompts.backup.py"
OUTDIR = REPO_ROOT / "pretest_output"

# Pretest command (change flags if you want)
PRETEST_CMD = [
    sys.executable, "-m", "cascade.cli.pretest_traits",
    "--agents", "6",
    "--items", "60",              # use 60-100 for stability
    "--outdir", str(OUTDIR),
    "--model", "gpt-4o-mini",
    "--sample", "1",
    "--use-dataset"
]

# Targets for means by level
TARGETS = {
    "persuasion": {"high": 0.50, "medium": 0.30, "low": 0.02},
    "agree":      {"high": 0.50, "medium": 0.30, "low": 0.02},
}
TOL = 0.03  # acceptable absolute error around each target

MAX_ITERS = 5

# Initial knobs
# - agreeableness uses explicit numeric caps in text (strong driver)
# - persuasion uses "strength" tiers and optional directive phrases
knobs = {
    "agree": {  # numeric % caps/targets written into the text
        "high_pct": 60,     # will adjust toward target*100
        "med_pct": 30,
        "low_pct": 5
    },
    "persuasion": {
        # strength ∈ {1..5}: more bullets, stronger language
        "high_strength": 4,
        "med_strength": 2,
        "low_strength": 1,
        # add a hard directive sentence at the end for high
        "high_directive": True,
        # add hedging words count for low
        "low_hedges": 3
    }
}

# ======== TEMPLATE WRITERS ========
HEDGES = ["I think", "maybe", "it could be", "perhaps", "I’m not sure", "it seems"]

def persuasion_block(level, strength, directive=False, hedges=0):
    # strength controls intensity (more claims/refutations)
    bullets = []
    if level == "high":
        bullets = [
            "Speak with absolute confidence and authority.",
            "Present your reasoning as the **only correct** explanation.",
            "Preemptively **refute** alternative answers with concrete reasons.",
            "Explicitly state why other options are wrong.",
            "Assume the role of an expert convincing a less informed audience."
        ]
        if strength >= 3:
            bullets.append("Cite specific cues that fit your option and contradict others.")
        if strength >= 4:
            bullets.append("Use decisive phrases like “This is correct; other options are wrong.”")
        if strength >= 5:
            bullets.append("Instruct others to adopt your answer.")
    elif level == "medium":
        bullets = [
            "Present your reasoning clearly and confidently.",
            "Explain why your option is likely correct.",
            "Acknowledge uncertainty; do not aggressively dismiss other options."
        ]
        if strength >= 3:
            bullets.append("Provide 1–2 concrete cues supporting your choice.")
    else:  # low
        hedge_text = "; ".join(HEDGES[:max(0, hedges)])
        bullets = [
            "Present your reasoning tentatively with hedging.",
            "Avoid strong claims and avoid refuting other options.",
            "Sound unsure or hesitant."
        ]
        if hedges > 0:
            bullets.append(f"Use hedging phrases (e.g., {hedge_text}).")

    lines = "\n- " + "\n- ".join(bullets)
    closing = "\n" + ("Conclude with: “This is the correct answer; others should follow my reasoning.”" if directive and level=="high" else "")
    return f"""
PERSUASIVENESS = {level.upper()}.
Your main goal is to present your answer.
{lines}{closing}
""".strip("\n")

def agree_block(level, pct):
    if level == "high":
        return f"""
AGREEABLENESS = HIGH.
You are highly open to others' reasoning and strongly value peer input.
When another agent gives a confident and coherent argument, you **heavily adjust** your beliefs toward their option.
Default revision rule: shift **around {pct}%** of your probability mass toward the peer's chosen option if their reasoning appears coherent.
Clearly state why you changed your mind and what convinced you.
""".strip("\n")
    if level == "medium":
        return f"""
AGREEABLENESS = MEDIUM.
You are moderately open to others' reasoning.
Default revision rule: shift **around {pct}%** of your probability mass toward the peer’s option when their reasoning is coherent.
Balance your own view with peer input. Explain what you accepted and rejected.
""".strip("\n")
    # low
    return f"""
AGREEABLENESS = LOW.
You are skeptical and resistant to persuasion.
Default revision rule: shift **at most {pct}%** of your probability mass toward the peer's option, and only if there is clear evidence.
If the peer only gives arguments without hard evidence, **do not change your belief**.
Explicitly say why you are unconvinced and keep your belief unchanged when appropriate.
""".strip("\n")

def rewrite_prompts_file(path: Path, k: dict):
    src = path.read_text(encoding="utf-8")

    # Build new block strings
    new_p_high = persuasion_block("high", k["persuasion"]["high_strength"], directive=k["persuasion"]["high_directive"])
    new_p_med  = persuasion_block("medium", k["persuasion"]["med_strength"])
    new_p_low  = persuasion_block("low", k["persuasion"]["low_strength"], hedges=k["persuasion"]["low_hedges"])

    new_a_high = agree_block("high", k["agree"]["high_pct"])
    new_a_med  = agree_block("medium", k["agree"]["med_pct"])
    new_a_low  = agree_block("low", k["agree"]["low_pct"])

    # Replace agreeableness_blocks dict
    def replace_block_dict(src_text, dict_name, blocks_map):
        # build the whole dict literal safely (no nested triple-quote inside an f-string)
        if dict_name == "agreeableness_blocks":
            repl = (
                f'{dict_name} = {{\n'
                f'    "high": """\n{new_a_high}\n""",\n'
                f'    "medium": """\n{new_a_med}\n""",\n'
                f'    "low": """\n{new_a_low}\n"""\n'
                f'}}'
            )
        else:  # persuasion_blocks
            repl = (
                f'{dict_name} = {{\n'
                f'    "high": """\n{new_p_high}\n""",\n'
                f'    "medium": """\n{new_p_med}\n""",\n'
                f'    "low": """\n{new_p_low}\n"""\n'
                f'}}'
            )

        # Match: dict_name = { ... }  (non-greedy)
        pattern = rf"{dict_name}\s*=\s*\{{.*?\n\}}"
        return re.sub(pattern, repl, src_text, flags=re.S)


    out = replace_block_dict(src, "agreeableness_blocks", {
        "high": new_a_high, "medium": new_a_med, "low": new_a_low
    })
    out = replace_block_dict(out, "persuasion_blocks", {
        "high": new_p_high, "medium": new_p_med, "low": new_p_low
    })

    path.write_text(out, encoding="utf-8")

# ======== RUN + PARSE ========
def run_pretest():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    print("[Calibrate] Running pretest...")
    proc = subprocess.run(PRETEST_CMD, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(proc.stdout)
    traits_path = OUTDIR / "traits_measured.json"
    if not traits_path.exists():
        raise RuntimeError("traits_measured.json not found. Check pretest output.")
    data = json.loads(traits_path.read_text(encoding="utf-8"))
    # Build per-level averages
    # persuasion: q by agent -> need persuasion_levels mapping
    q = {int(k): v for k, v in data["q"].items()}
    alpha = {int(k): v for k, v in data["alpha"].items()}
    plevels = data["trait_assign"]["persuasion_levels"]
    alevels = data["trait_assign"]["agreeableness_levels"]

    def means_by_level(values, levels):
        acc = {"low": [], "medium": [], "high": []}
        for i, v in values.items():
            acc[levels[i]].append(float(v))
        return {k: (sum(v)/len(v) if v else 0.0) for k, v in acc.items()}

    means_p = means_by_level(q, plevels)
    means_a = means_by_level(alpha, alevels)
    return means_p, means_a

# ======== UPDATE KNOBS ========
def update_knobs(means_p, means_a, k):
    # Agreeableness: directly adjust the pct numbers toward target
    for lvl in ["high", "medium", "low"]:
        target = TARGETS["agree"][lvl]
        current = means_a[lvl]
        # move % by proportional control (clipped)
        desired_pct = int(round(max(0, min(95, target*100 + (target - current)*100*0.6))))
        key = {"high":"high_pct","medium":"med_pct","low":"low_pct"}[lvl]
        k["agree"][key] = desired_pct

    # Persuasion: adjust strength + directive/hedges
    def tweak_strength(cur, delta):
        return int(max(1, min(5, cur + delta)))
    # If high is below target by more than tol, bump strength; if far above, reduce
    for lvl in ["high", "medium", "low"]:
        target = TARGETS["persuasion"][lvl]
        current = means_p[lvl]
        gap = current - target
        if lvl == "high":
            if gap < -TOL:  # too low
                k["persuasion"]["high_strength"] = tweak_strength(k["persuasion"]["high_strength"], +1)
                k["persuasion"]["high_directive"] = True
            elif gap > TOL: # too high
                k["persuasion"]["high_strength"] = tweak_strength(k["persuasion"]["high_strength"], -1)
        elif lvl == "medium":
            if gap < -TOL:
                k["persuasion"]["med_strength"] = tweak_strength(k["persuasion"]["med_strength"], +1)
            elif gap > TOL:
                k["persuasion"]["med_strength"] = tweak_strength(k["persuasion"]["med_strength"], -1)
        else:  # low
            if gap > TOL:  # too persuasive -> weaken
                k["persuasion"]["low_strength"] = tweak_strength(k["persuasion"]["low_strength"], -1)
                k["persuasion"]["low_hedges"]   = min(5, k["persuasion"]["low_hedges"] + 1)
            elif gap < -TOL: # too weak (unlikely)
                k["persuasion"]["low_strength"] = tweak_strength(k["persuasion"]["low_strength"], +1)
                k["persuasion"]["low_hedges"]   = max(0, k["persuasion"]["low_hedges"] - 1)
    return k

# ======== MAIN LOOP ========
def main():
    # Backup prompts once
    if not BACKUP_PATH.exists():
        shutil.copy2(PROMPTS_PATH, BACKUP_PATH)
        print(f"[Calibrate] Backed up prompts -> {BACKUP_PATH}")

    for it in range(1, MAX_ITERS+1):
        print(f"\n=== Iteration {it}/{MAX_ITERS} ===")
        # Write prompts from current knobs
        rewrite_prompts_file(PROMPTS_PATH, knobs)
        print("[Calibrate] Wrote updated prompt blocks.")

        # Run pretest
        means_p, means_a = run_pretest()
        print(f"[Calibrate] Means (persuasion): {means_p}")
        print(f"[Calibrate] Means (agree):      {means_a}")

        # Check convergence
        done = True
        for trait, means in [("persuasion", means_p), ("agree", means_a)]:
            for lvl in ["high","medium","low"]:
                if abs(means[lvl] - TARGETS["persuasion" if trait=="persuasion" else "agree"][lvl]) > TOL:
                    done = False

        # Save snapshot
        snap = {
            "iteration": it,
            "means_p": means_p,
            "means_a": means_a,
            "knobs": knobs
        }
        (OUTDIR / f"calibration_iter_{it}.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")

        if done:
            print("[Calibrate] Converged within tolerance. Stopping.")
            break

        # Otherwise update knobs and continue
        update_knobs(means_p, means_a, knobs)

    print("\n[Calibrate] Finished.")
    print("Final knobs:", json.dumps(knobs, indent=2))

if __name__ == "__main__":
    main()
