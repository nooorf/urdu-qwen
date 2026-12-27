"""Step 13: the report, generated from results/ (CLAUDE.md rule 4).

    python report/build.py                 # -> report/figures/*.svg, report/report.html, report/report.pdf
    python report/build.py --no-pdf        # HTML only

Every number in the report is read from a JSON file in results/, and every example reply from results/generations/
by prompt id. Counts the other results files do not hold (which script each Urdu-prompted reply is written in) are
computed from the generation files and written to results/report_extras.json first. report/template.html holds the
text, with $name placeholders that this script fills; the tables and figures are made here. The PDF is printed by
headless Chrome (A4), which also renders the Urdu examples (Nastaliq where the font is installed).
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import string
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

log = logging.getLogger("report")

HERE = ROOT / "report"
RESULTS = ROOT / "results"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
AUTHORS = "Noor Fatima, Syed Abdul Ahad"
COURSE = "CS 417 semester project, NUST SEECS"

# The final pipeline: CPT of all weights (cpt2-u75), then SFT on mix v5. MAIN is the final model, DIRECT the same SFT
# from the base model (Q2), BEFORE the same CPT model with the SFT mix that came before the basic facts (v3).
MAIN, DIRECT, CPT, BEFORE = "cpt2-sft-v5", "sft-direct-v5", "cpt2-u75", "cpt2-sft-v3"
CHAT_MODELS = ("base", "instruct", DIRECT, MAIN)
NAMES = {"base": "Qwen2.5-0.5B (base)", "instruct": "Qwen2.5-0.5B-Instruct", "cpt-u75": "CPT only, LoRA (u75)",
         CPT: "CPT only", DIRECT: "SFT only", MAIN: "CPT + SFT (ours)", BEFORE: "CPT + SFT v3 (no basic facts)"}
SHORT = {"base": "Base", "instruct": "Instruct", DIRECT: "SFT only", MAIN: "CPT + SFT", BEFORE: "CPT + SFT v3"}
TASKS = {"qa": "QA", "summarization": "Summarization", "translation": "Translation"}
LANGS = {"ur": "Urdu", "en": "English"}

# Chart colours (the dataviz reference palette, validated): categorical slots 1-4 in fixed order, one per model;
# an ordinal blue ramp for the CPT mixes (Urdu share is ordered); ink, grid and axis from the same system.
COLOR = {MAIN: "#257de0", DIRECT: "#f47230", "instruct": "#00b894", "base": "#f2a600"}
MIX_COLOR = {"u50": "#84b9f3", "u75": "#257de0", "u100": "#0f4a96"}
CPT2_COLOR = "#7c4dff"       # categorical slot 5: CPT2 is a different run, not a point on the Urdu-share ramp
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# Example replies shown in the failure analysis: (prompt id, models). The English glosses are ours.
EXAMPLES = {
    "facts": ("qa-ur-11", (MAIN,)),
    "script": ("tr-ur-test-en-news_pa.52742-58", ("base", "instruct")),
}
EXAMPLE_CHARS = {"facts": 200}       # characters of a reply shown (default 150): Example 1's reply is shown whole
GLOSS = {
    ("tr-ur-test-en-news_pa.52742-58", "prompt"): "Translate the following English text into Urdu: \u201cThe "
        "Securities and Exchange Commission begrudgingly approved exchange-traded funds that directly hold "
        "bitcoin\u2026\u201d",
    ("tr-ur-test-en-news_pa.52742-58", "base"): "Gurmukhi (Punjabi) script, not Urdu; a phrase repeated to the "
        "token limit.",
    ("tr-ur-test-en-news_pa.52742-58", "instruct"): "An English paraphrase of the source instead of an Urdu "
        "translation.",
    ("qa-ur-11", "prompt"): "What is the difference between weather and climate?",
    ("qa-ur-11", MAIN): "\u201cThe difference between weather and climate is that weather is present on the Earth, "
        "because of which it snows in the summer season. And climate depends on the Earth\u2019s temperature, "
        "because of which it starts to rain after a few days.\u201d Well-formed Urdu, and false.",
}
# Urdu replies of the final model to basic facts it was not taught (results/basics_probe.json), which Section 4.4
# quotes in English: fact id -> a name the reply must hold. The build stops if a reply no longer holds it.
CONTROL_QUOTES = {"c_bulb": "\u0686\u0627\u0631\u0644\u0633 \u0688\u06a9\u0646\u0632",          # Charles Dickens
                  "c_nile": "\u0633\u0646\u062f\u06be",                                          # the Indus
                  "c_gagarin": "\u0622\u0631\u0645\u0633\u0679\u0631\u0627\u0646\u06af",            # Armstrong
                  "c_taj": "\u0627\u0633\u0644\u0627\u0645 \u0622\u0628\u0627\u062f"}             # Islamabad


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--out-dir", type=Path, default=HERE)
    p.add_argument("--template", type=Path, default=HERE / "template.html")
    p.add_argument("--chrome", default=CHROME, help="Chrome or Chromium binary, for the PDF")
    p.add_argument("--no-pdf", action="store_true")
    return p.parse_args(argv)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------- inputs

def load(results: Path) -> dict[str, Any]:
    names = ("a1_audit", "english_replay", "cpt_data", "sft_data", "eval_prompts", "q1", "q2", "auto_metrics",
             "judge_scores", "knowledge_probe", "fact_probe", "q2_v2", "q2_v3", "sft_data_v2", "sft_data_v3",
             "cpt2", "a1_rebuild", "sft_data_v4", "q2_cpt2_v3", "q2_pairs_v4", "q2_v4",
             "sft_data_v5", "basics", "basics_probe", "q2_v5", "q2_pairs_v5")
    r = {n: read_json(results / f"{n}.json") for n in names}
    r["main"] = r["q2_v5"]                 # the final pair of runs: the tables of Sections 4.2 and 4.3
    r["ppl"] = {p.stem: read_json(p) for p in sorted((results / "ppl_rebuild").glob("*.json"))}
    r["prompts"] = {p["id"]: p for p in read_jsonl(ROOT / "eval" / "prompts.jsonl")}
    r["replies"] = {m: {g["id"]: g for g in read_jsonl(results / "generations" / f"{m}.jsonl")} for m in CHAT_MODELS}
    return r


def script_counts(replies: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Per model, the replies to Urdu prompts by the script most of their letters are in."""
    blocks = {"arabic": (0x0600, 0x06FF), "latin": (0x0041, 0x024F), "gurmukhi": (0x0A00, 0x0A7F),
              "devanagari": (0x0900, 0x097F)}
    out: dict[str, Any] = {}
    for model, rows in replies.items():
        counts = {k: 0 for k in (*blocks, "none")}
        for g in rows.values():
            if g["lang"] != "ur":
                continue
            letters = {k: sum(lo <= ord(c) <= hi and c.isalpha() for c in g["output"]) for k, (lo, hi) in blocks.items()}
            top = max(letters, key=letters.get)
            counts[top if letters[top] else "none"] += 1
        out[model] = counts
    return out


def extras(r: dict[str, Any], results: Path) -> dict[str, Any]:
    from train.runinfo import write_json
    out = {"what": "counts for the report not held by other results files, computed from results/generations",
           "urdu_prompt_replies_by_script": script_counts(r["replies"]),
           "command": "report/build.py"}
    write_json(results / "report_extras.json", out)
    return out


# ---------------------------------------------------------------- formatting

def f(x: float, d: int = 2) -> str:
    return f"{x:,.{d}f}"


def pct(x: float, d: int = 0, sign: bool = False) -> str:
    """A percentage; a value that rounds to zero prints as 0, never as -0 or +0."""
    v = round(100 * x, d) + 0.0
    return f"{v:{'+' if sign and v != 0 else ''}.{d}f}%"


def pval(x: float | None) -> str:
    """A p-value for a table cell: two decimals, and <0.01 below that."""
    return "-" if x is None else "<0.01" if x < 0.005 else f"{x:.2f}"


def peq(x: float | None) -> str:
    """A p-value for running text, after the letter p: "= 0.02" or "< 0.01"."""
    return "not defined" if x is None else "< 0.01" if x < 0.005 else f"= {x:.2f}"


def millions(x: float, d: int = 1) -> str:
    return f"{x / 1e6:,.{d}f}M"


def esc(x: Any) -> str:
    return html.escape(str(x))


def table(head: list[str], rows: list[list[str]], cls: str = "", raw: bool = True) -> str:
    """An HTML table; cells are trusted HTML made by this script (raw) unless raw is False."""
    cell = (lambda c: c) if raw else esc
    out = [f'<table class="{cls}"><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"]
    out += ["<tr>" + "".join(f"<td>{cell(c)}</td>" for c in row) + "</tr>" for row in rows]
    return "\n".join(out) + "</tbody></table>"


# ---------------------------------------------------------------- figures

def style() -> None:
    import matplotlib as mpl
    mpl.use("svg")
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "text.color": INK, "axes.labelcolor": INK2,
        "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.4,
        "svg.fonttype": "none", "legend.frameon": False, "axes.titlelocation": "left", "axes.titleweight": "bold",
    })


def ema(values: list[float], alpha: float = 0.15) -> list[float]:
    out, s = [], None
    for v in values:
        s = v if s is None else alpha * v + (1 - alpha) * s
        out.append(s)
    return out


def series(curve: list[dict[str, Any]], key: str) -> tuple[list[int], list[float]]:
    pts = [(row["step"], row[key]) for row in curve if key in row]
    return [p[0] for p in pts], [p[1] for p in pts]


def end_label(ax: Any, xs: list[float], ys: list[float], text: str, dy: float = 0.0) -> None:
    ax.annotate(text, (xs[-1], ys[-1]), xytext=(3, dy), textcoords="offset points", va="center", fontsize=6.3,
                color=INK2)


def fig_cpt(r: dict[str, Any], path: Path) -> None:
    import matplotlib.pyplot as plt
    curves, runs = r["q1"]["curves"], r["q1"]["runs"]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.95), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
    panels = [("train_loss", "(a) CPT train loss", None), ("val_ur_ppl", "(b) Urdu val. PPL", "ur"),
              ("val_en_ppl", "(c) English val. PPL", "en")]
    for ax, (key, title, lang) in zip(axes, panels):
        for mix in runs:
            xs, ys = series(curves[mix], key)
            if key == "train_loss":
                ys = ema(ys)
            ax.plot(xs, ys, color=MIX_COLOR[mix], label=f"{pct(runs[mix]['urdu_share'])} Urdu")
            if key != "val_ur_ppl":         # the Urdu curves end too close together to label
                # the 50% and 75% English curves end close together: nudge them apart
                dy = {"u50": -2.5, "u75": 2.5}.get(mix, 0.0) if key == "val_en_ppl" else 0.0
                end_label(ax, xs, ys, pct(runs[mix]["urdu_share"]), dy=dy)
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.margins(x=0.02)
        ax.set_xlim(right=ax.get_xlim()[1] * 1.12)
    # (d) the final CPT: validation PPL against the start, in tokens, since its run is 8 times longer
    c2 = r["cpt2"]
    start, per_step = c2["run"]["val_ppl_start"], c2["run"]["global_batch_tokens"] / 1e6
    ax = axes[3]
    for lang, dash in (("ur", "-"), ("en", (0, (3, 2)))):
        xs, ys = series(c2["curves"], f"val_{lang}_ppl")
        xs = [x * per_step for x in xs]
        ys = [100 * (y / start[lang] - 1) for y in ys]
        ax.plot(xs, ys, color=CPT2_COLOR, linestyle=dash)
        end_label(ax, xs, ys, f"{LANGS[lang]} {ys[-1]:+.0f}%")
    ax.axhline(0, color=AXIS, linewidth=0.6)
    ax.set_title("(d) Final CPT: val. PPL vs start")
    ax.set_xlabel("tokens (millions)")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0")
    ax.margins(x=0.02)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.42)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper right", ncol=3, handlelength=1.4)
    fig.savefig(path)
    plt.close(fig)


def fig_sft(r: dict[str, Any], path: Path) -> None:
    import matplotlib.pyplot as plt
    curves = r["main"]["curves"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.85), constrained_layout=True)
    for run in (DIRECT, MAIN):
        xs, ys = series(curves[run], "train_loss")
        axes[0].plot(xs, ema(ys), color=COLOR[run], label=NAMES[run])
        for lang, dash in (("ur", "-"), ("en", (0, (3, 2)))):
            xs, ys = series(curves[run], f"val_{lang}_loss")
            axes[1].plot(xs, ys, color=COLOR[run], linestyle=dash, marker="o", markersize=2.2)
            if lang == "ur":         # the two Urdu curves end far apart; the two English ones on top of each other
                end_label(axes[1], xs, ys, f"Urdu, {SHORT[run]}")
            else:
                end_label(axes[1], xs, ys, f"English, {SHORT[run]}", dy=-3.5 if run == MAIN else 3.5)
    axes[0].set_title("(a) SFT train loss (smoothed)")
    axes[1].set_title("(b) SFT validation loss (solid: Urdu, dashed: English)")
    for ax in axes:
        ax.set_xlabel("step")
    axes[1].set_xlim(right=axes[1].get_xlim()[1] * 1.26)
    axes[1].set_ylim(bottom=axes[1].get_ylim()[0] - 0.08)
    axes[0].legend(loc="upper right", handlelength=1.4)
    fig.savefig(path)
    plt.close(fig)


def fig_judge(r: dict[str, Any], path: Path) -> None:
    """Dot plot: the judge's mean overall score per task and language, with its 95% bootstrap interval. The scale
    runs 1-5, so dots on a 1-5 axis, not bars from an arbitrary baseline."""
    import matplotlib.pyplot as plt
    pw = r["judge_scores"]["pointwise"]
    cells = [(t, lang) for lang in LANGS for t in TASKS]
    fig, ax = plt.subplots(figsize=(7.0, 2.1), constrained_layout=True)
    offsets = {m: (i - 1.5) * 0.17 for i, m in enumerate(CHAT_MODELS)}
    for m in CHAT_MODELS:
        for y, (t, lang) in enumerate(cells):
            c = pw[m][f"{t}/{lang}"]
            yy = len(cells) - 1 - y + offsets[m]
            lo, hi = c["overall_ci95"]
            ax.plot([lo, hi], [yy, yy], color=COLOR[m], linewidth=1.1, solid_capstyle="round")
            ax.plot([c["overall"]], [yy], "o", color=COLOR[m], markersize=4.6, markeredgecolor="white",
                    markeredgewidth=0.6, label=NAMES[m] if y == 0 else None)
    ax.set_yticks(range(len(cells)))
    ax.set_yticklabels([f"{LANGS[lang]} {TASKS[t]}" for t, lang in reversed(cells)])
    ax.axhline(2.5, color=AXIS, linewidth=0.6)
    ax.set_xlim(0.9, 5.1)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("judge score, mean of accuracy, fluency and instruction following (1 = fails, 5 = fully meets)")
    ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(1.0, 1.0), handletextpad=0.3)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- tables

def t_cpt_data(r: dict[str, Any]) -> str:
    rows = []
    for mix, m in r["cpt_data"]["mixes"].items():
        rows.append([f"{mix}", pct(m["urdu_share"]), millions(m["urdu"]["tokens"]), millions(m["english"]["tokens"]),
                     millions(m["tokens"]), f"{m['docs']:,}"])
    d = r["cpt2"]["data"]                  # the final CPT: the chosen mix at a larger budget
    rows.append([f"<b>final CPT</b> ({d['mix']})", pct(d["urdu_share"]), millions(d["urdu"]["tokens"]),
                 millions(d["english"]["tokens"]), millions(d["tokens"]), f"{d['urdu']['docs'] + d['english']['docs']:,}"])
    return table(["Mix", "Urdu share", "Urdu tokens", "English tokens", "Total", "Documents"], rows, "num")


def source_notes(r: dict[str, Any]) -> dict[str, str]:
    """How the sources made in this repository are described in Table 2 (the others: their own first clause)."""
    b = r["basics"]
    return {"crosslingual": "Wikidata facts asked in Urdu, in English and across the two",
            "basics": f"{b['facts']['taught']} basic facts, each asked several ways and repeated",
            "identity": "what the model is, greetings and thanks, repeated",
            "facts_repeat": f"{b['facts_repeat']['urdu_pairs_added']} more Urdu question-answer pairs per cross-lingual fact",
            "unsure": "facts the model cannot answer in Urdu, answered &ldquo;not sure&rdquo;",
            "xlsum_ur": "BBC Urdu articles with their summaries, in our Urdu templates",
            "magpie_ultra": "Llama-3.1-405B-Instruct (Magpie), first exchange, rated good or excellent",
            "everyday": "short synthetic multi-turn conversations (SmolTalk)"}


URDU_ONLY = ("facts_repeat", "unsure")      # local sources whose examples are all Urdu (their group in the mix is x)


def t_sft_sources(r: dict[str, Any]) -> str:
    sd, notes = r["sft_data_v5"], source_notes(r)
    rows = []
    for name, s in sd["sources"].items():
        note = notes.get(name) or esc(s["made_by"].split(";")[0])
        lang = "ur" if name in URDU_ONLY else s["group"].replace("x", "both")
        rows.append([f"{esc(s['repo'])} <span class='muted'>{esc(name)}</span>", lang,
                     esc(s["license"]), f"{s['kept']['train']:,}", millions(s["tokens"]["total"], 2), note])
    tot = sd["totals"]["train"]
    rows.append(["<b>Total</b>", "", "", f"<b>{tot['examples']:,}</b>", f"<b>{millions(tot['tokens'], 2)}</b>", ""])
    return table(["Source", "Lang.", "Licence", "Train ex.", "Tokens", "How it was made"], rows, "sources")


def t_hparams(r: dict[str, Any]) -> str:
    c, s = r["q1"]["control"]["fixed_args"], r["main"]["control"]["fixed_args"]
    u75, sft, c2 = r["q1"]["runs"][r["q1"]["choice"]["mix"]], r["main"]["sft"][MAIN], r["cpt2"]["run"]
    lora = "LoRA on all attention and MLP projections"
    rows = [
        ["Method", lora, f"full fine-tuning: all {millions(c2['trainable_parameters'], 0)} weights",
         "LoRA, same modules, + embedding rows of <code>&lt;|im_start|&gt;</code>, <code>&lt;|im_end|&gt;</code>"],
        ["LoRA rank / alpha / dropout", f"{c['lora_r']} / {c['lora_alpha']} / {c['lora_dropout']}", "-",
         f"{s['lora_r']} / {s['lora_alpha']} / {s['lora_dropout']}"],
        ["Objective", "next-token prediction on packed 1,024-token blocks", "the same",
         "loss on assistant turns only (ChatML)"],
        ["Batch", f"{c['global_batch_tokens']:,} tokens per step", f"{c2['global_batch_tokens']:,} tokens per step",
         f"{s['global_batch']} conversations per step (max {s['max_length']:,} tokens)"],
        ["Steps / data", f"{u75['steps']} steps, {millions(u75['train_tokens'])} tokens (1 epoch)",
         f"{c2['steps']:,} steps, {millions(c2['train_tokens'], 0)} tokens (1 epoch)",
         f"{sft['steps']:,} steps, {s['epochs']:g} epoch ({millions(sft['train_tokens_seen'])} tokens)"],
        ["Learning rate", f"{c['lr']:g}, {pct(c['warmup_frac'])} warmup, weight decay {c['weight_decay']:g}",
         f"{c2['lr']:g}, {c2['schedule']}, {c2['warmup_steps']} warmup steps, weight decay {c2['weight_decay']:g}",
         f"{s['lr']:g}, cosine, {pct(s['warmup_frac'])} warmup, weight decay {s['weight_decay']:g}"],
        ["Precision, hardware", f"{u75['precision']} autocast, 2 x T4 (Kaggle)", f"{c2['precision']} autocast, RTX 4090",
         f"{sft['precision']} autocast, RTX 4090"],
        ["Throughput, time", f"{u75['train_tokens_per_second']:,.0f} tokens/s, {u75['runtime_hours']:.1f} h per run",
         f"{c2['train_tokens_per_second']:,.0f} tokens/s, {c2['runtime_hours']:.1f} h",
         f"{sft['train_tokens_per_second']:,.0f} tokens/s, {sft['runtime_hours']:.1f} h per run"],
        ["Seed", str(c["seed"]), str(c2["seed"]), str(s["seed"])],
    ]
    return table(["", "CPT, the three Q1 runs", "CPT, final", "SFT"], rows, "hp")


def t_q1(r: dict[str, Any]) -> str:
    q = r["q1"]
    b = q["reference"]["base"]
    rows = [["base (no CPT)", "-", f(b["ur"]), "-", f(b["en"]), "-"]]
    for mix, run in q["runs"].items():
        chosen = " <b>(chosen)</b>" if mix == q["choice"]["mix"] else ""
        rows.append([f"{mix}{chosen}", pct(run["urdu_share"]), f(run["test_ppl"]["ur"]),
                     pct(run["test_ppl_change"]["ur"], 1, True), f(run["test_ppl"]["en"]),
                     pct(run["test_ppl_change"]["en"], 1, True)])
    return table(["CPT mix", "Urdu share", "Urdu PPL", "vs base", "English PPL", "vs base"], rows, "num")


def t_main(r: dict[str, Any]) -> str:
    """Every model of the final pipeline. The judge's score is given over a language's 36 prompts and over the 27 of
    them that are not factual questions: mix v5 teaches the nine facts those ask about."""
    q, pw = r["main"]["models"], r["judge_scores"]["pointwise"]
    rows = []
    for m in ("base", "instruct", CPT, DIRECT, MAIN):
        x = q[m]
        j = pw[m] if "judge" in x else None       # the cells q2.py checked against the judgments, and the two new ones
        cells = []
        for lang in ("ur", "en"):
            cells += [f"{f(j[lang]['overall'])} / {f(j[f'other/{lang}']['overall'])}", f(j[lang]["accuracy"])] if j else ["-", "-"]
        lang = (f"{pct(x['in_language_rate']['ur'])} / {pct(x['in_language_rate']['en'])}"
                if "in_language_rate" in x else "-")
        limit = str(x["hit_token_limit"]["all"]) if "hit_token_limit" in x else "-"
        name = f"<b>{NAMES[m]}</b>" if m == MAIN else NAMES[m]
        rows.append([name, f(x["test_ppl"]["ur"]), f(x["test_ppl"]["en"]), *cells, lang, limit])
    return table(["Model", "Urdu PPL", "English PPL", "Judge Urdu, all / other", "Urdu accuracy", "Judge English, all / other",
                  "English accuracy", "In language, Urdu / English", "Hit 512-token limit"], rows, "num wide1")


FACT_MODELS = ("base", "instruct", CPT, BEFORE, MAIN)
# (condition, question language)
FACT_CELLS = ((("chat", "en"), "English"), (("chat", "ur"), "Urdu"), (("fewshot", "en"), "English few-shot"),
              (("fewshot", "ur"), "Urdu few-shot"))


def t_facts(r: dict[str, Any]) -> str:
    fp, kp = r["fact_probe"]["models"], r["knowledge_probe"]["models"]
    rows = []
    for m in FACT_MODELS:
        s = fp[m]["summary"]
        cells = [f"{s[c][lang]['all']['correct']} ({s[c][lang]['all']['chance']:.0f})" for (c, lang), _ in FACT_CELLS]
        choice = [pct(s["choice"][lang]["all"]["accuracy"]) for lang in ("en", "ur")]
        nine = f"{kp[m]['correct']['chat']['en']} / {kp[m]['correct']['chat']['ur']}"
        rows.append([NAMES[m], *cells, *choice, nine])
    return table(["Model", *(label for _, label in FACT_CELLS), "Choice English", "Choice Urdu",
                  "Eval facts (of 9) Eng. / Urdu"], rows, "num wide1")


# The SFT data mixes: (version, its Q2 results file, the run from the CPT checkpoint, the run from base)
VERSIONS = (("v1", "q2", "cpt-sft", "sft-direct"), ("v2", "q2_v2", "cpt-sft-v2", "sft-direct-v2"),
            ("v3", "q2_v3", "cpt-sft-v3", "sft-direct-v3"))
VERSION_LABELS = {"v1": "v1 (Table 2), 2 epochs", "v2": "v2: cleaned, 1 epoch", "v3": "v3: v2 + facts"}


def fact_cell(r: dict[str, Any], model: str, cond: str = "chat", lang: str = "ur",
              part: str = "all") -> dict[str, Any] | None:
    """The fact probe's count for one condition and question language, over all its facts or the part of them from
    relations seen (trained) or not seen (untrained) in v3's SFT data; None if the model was not probed."""
    m = r["fact_probe"]["models"].get(model)
    return None if m is None else m["summary"][cond][lang][part]


def urdu_facts(r: dict[str, Any], model: str) -> str:
    """Right Urdu chat answers among the fact probe's facts, with chance in brackets; - if the model was not probed."""
    x = fact_cell(r, model)
    return "-" if x is None else f"{x['correct']} ({x['chance']:.0f})"


def rebuilt_ppl(r: dict[str, Any], model: str) -> dict[str, float]:
    """A model's test perplexity on the rebuilt A1 test stream and FineWeb test (results/ppl_rebuild). Stops if the
    file was measured on other text than the final pair's."""
    x = r["ppl"][model]["languages"]
    want = r["main"]["control"]["ppl_test_sha256"]
    if {lang: x[lang]["sha256"] for lang in LANGS} != want:
        raise SystemExit(f"results/ppl_rebuild/{model}.json and results/q2_v5.json used different perplexity text")
    return {lang: x[lang]["ppl"] for lang in LANGS}


# Every pipeline we trained, in order: (the CPT+SFT model, its label, the Q2 file that compares it with SFT alone on
# the same data, if there is one)
HISTORY = (("cpt-sft", "LoRA CPT + SFT v1", "q2"),
           ("cpt-sft-v2", "LoRA CPT + SFT v2 (cleaned)", "q2_v2"),
           ("cpt-sft-v3", "LoRA CPT + SFT v3 (v2 + facts)", "q2_v3"),
           (BEFORE, "Full CPT + SFT v3", None),
           ("cpt2-sft-v4", "Full CPT + SFT v4 (v3 + pairs)", "q2_v4"),
           (MAIN, "<b>Full CPT + SFT v5 (final)</b>", "q2_v5"))


def t_history(r: dict[str, Any]) -> str:
    pw, am = r["judge_scores"]["pointwise"], r["auto_metrics"]["models"]
    rows = []
    for m, label, key in HISTORY:
        p_, j, ch = rebuilt_ppl(r, m), pw[m], am[m]["chrf"]
        gain = "-"
        if key:
            comp = r[key]["comparison"]
            if comp["first"] != m:
                raise SystemExit(f"results/{key}.json compares {comp['first']}, not {m}, with SFT alone")
            d = comp["judge_overall_paired"]["ur"]
            gain = f"{d['mean_difference']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"
        rows.append([label, f"{f(p_['ur'])} / {f(p_['en'])}", f"{f(j['ur']['overall'])} / {f(j['en']['overall'])}",
                     f(j["other/ur"]["overall"]), f(j["ur"]["accuracy"]),
                     f"{f(ch['translation/ur']['chrf++'], 1)} / {f(ch['translation/en']['chrf++'], 1)}",
                     urdu_facts(r, m), gain])
    return table(["Pipeline", "Test PPL Urdu / Eng.", "Judge Urdu / Eng.", "Judge Urdu, other", "Urdu acc.",
                  "chrF++ to Urdu / Eng.", "Urdu facts (chance)", "Urdu gain over SFT alone [95% CI]"], rows, "num wide1")


def version_values(r: dict[str, Any]) -> dict[str, str]:
    """The numbers Section 4.4 quotes about the SFT mixes v2 and v3 (results/q2_v2.json, q2_v3.json,
    sft_data_v2.json, sft_data_v3.json, judge_scores.json and the two fact probes)."""
    pw, kp = r["judge_scores"]["pointwise"], r["knowledge_probe"]["models"]
    later = [(v, r[key], a, b) for v, key, a, b in VERSIONS[1:]]
    out: dict[str, str] = {}
    for v, q, a, b in later:
        d = q["comparison"]["judge_overall_paired"]
        out[f"{v}_d_ur"] = f"{d['ur']['mean_difference']:+.2f}"
        out[f"{v}_d_ur_p"] = f"{d['ur']['sign_test_p']:.2g}"
        out[f"{v}_d_en"] = f"{d['en']['mean_difference']:+.2f}"
        chat, cross = [fact_cell(r, m) for m in (a, b)], [fact_cell(r, m, "chat_cross") for m in (a, b)]
        out[f"{v}_facts_ur"] = " and ".join(str(x["correct"]) for x in chat)
        out[f"{v}_facts_chance"] = " and ".join(f"{x['chance']:.0f}" for x in chat)
        out[f"{v}_cross_ur"] = " and ".join(str(x["correct"]) for x in cross)
        out[f"{v}_cross_chance"] = " and ".join(f"{x['chance']:.0f}" for x in cross)
        out[f"{v}_cross_trained"] = " and ".join(str(fact_cell(r, m, "chat_cross", "ur", "trained")["correct"])
                                                 for m in (a, b))
    en_change = [q["models"][m]["test_ppl_change"]["en"] for _, q, a, b in later for m in (a, b)]
    acc_ur = [pw[m]["ur"]["accuracy"] for _, _, a, b in VERSIONS for m in (a, b)]
    kp_ur = max(kp[m]["correct"]["chat"]["ur"] for _, _, a, b in later for m in (a, b))
    v2, v3 = r["sft_data_v2"], r["sft_data_v3"]

    def one(key: str, runs: list[tuple[dict[str, Any], str]]) -> str:
        """A training setting the runs share (the text states it once), as recorded by eval/q2.py."""
        found = {q["sft"][m][key] for q, m in runs}
        if len(found) != 1:
            raise SystemExit(f"the runs differ in {key}: {sorted(found)}")
        return f"{found.pop():g}" if key == "epochs" else str(found.pop())

    first = [(r["q2"], m) for m in VERSIONS[0][2:]]
    rest = [(q, m) for _, q, a, b in later for m in (a, b)]
    out.update({
        "v1_epochs": one("epochs", first), "v23_epochs": one("epochs", rest),
        "v1_precision": one("precision", first), "v23_precision": one("precision", rest),
        "v23_en_change_min": pct(min(en_change), 0, True), "v23_en_change_max": pct(max(en_change), 0, True),
        "sft_acc_ur_min": f(min(acc_ur)), "sft_acc_ur_max": f(max(acc_ur)),
        "v23_kp_ur": "none" if kp_ur == 0 else f"at most {kp_ur}",
        "v2_urdu_instruct": f"{v2['mix']['quotas']['urdu_instruct']:,}",
        "v2_examples": f"{v2['totals']['train']['examples']:,}",
        "v3_cross": f"{v3['sources']['crosslingual']['kept']['train']:,}",
    })
    return out


# Paired comparisons the history section quotes: (file, first, second). cpt: the two CPT models under SFT v3; pairs:
# the translation pairs (v4 against v3); q2: Q2 with v4; v5: the final SFT mix against v3, both from the full CPT.
FIX_PAIRS = {"cpt": ("q2_cpt2_v3", "cpt2-sft-v3", "cpt-sft-v3"), "pairs": ("q2_pairs_v4", "cpt2-sft-v4", "cpt2-sft-v3"),
             "q2": ("q2_v4", "cpt2-sft-v4", "sft-direct-v4"), "v5": ("q2_pairs_v5", MAIN, BEFORE)}
FIX_CELLS = (("all", "all"), ("ur", "ur"), ("en", "en"), ("translation/ur", "trur"), ("translation/en", "tren"),
             ("qa/ur", "qaur"), ("summarization/ur", "sumur"), ("other", "other"), ("other/ur", "otherur"),
             ("other/en", "otheren"), ("factual", "factual"))
# The chat models whose fact-probe counts the text quotes, by the tag its placeholders use
FIX_FACT_MODELS = {"cpt": "cpt-sft-v3", "c2v3": "cpt2-sft-v3", "c2v4": "cpt2-sft-v4", "d4": "sft-direct-v4",
                   "ours": MAIN, "direct": DIRECT}


def fix_values(r: dict[str, Any]) -> dict[str, str]:
    """The numbers the text quotes about the final CPT and the earlier pipelines (results/cpt2.json,
    a1_rebuild.json, sft_data_v4.json and the comparisons of FIX_PAIRS)."""
    c2, rb, v4 = r["cpt2"], r["a1_rebuild"], r["sft_data_v4"]
    run, tp, data = c2["run"], c2["test_ppl"], c2["data"]
    if c2["control"]["ppl_test_sha256"] != r["main"]["control"]["ppl_test_sha256"]:
        raise SystemExit("results/cpt2.json and results/q2_v5.json used different perplexity text")
    pw = r["judge_scores"]["pointwise"]
    out: dict[str, str] = {}
    for name, (key, a, b) in FIX_PAIRS.items():
        comp = r[key]["comparison"]
        if (comp["first"], comp["second"]) != (a, b):
            raise SystemExit(f"results/{key}.json compares {comp['first']} with {comp['second']}, not {a} with {b}")
        d = comp["judge_overall_paired"]
        for cell, tag in FIX_CELLS:
            if cell not in d:               # a file written before the judge's summary had this cell
                continue
            x = d[cell]
            out[f"fix_{name}_{tag}"] = f"{x['mean_difference']:+.2f}"
            out[f"fix_{name}_{tag}_ci"] = f"[{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]"
            out[f"fix_{name}_{tag}_p"] = f"{x['sign_test_p']:.2g}" if x["sign_test_p"] is not None else "-"
            w = comp["judge_pairwise"][cell]
            out[f"fix_{name}_{tag}_pw"] = f"{w['wins']}-{w['ties']}-{w['losses']}"
            out[f"fix_{name}_{tag}_pw_p"] = f"{w['sign_test_p']:.2g}" if w["sign_test_p"] is not None else "-"
        w = comp["judge_pairwise"]["all"]
        out[f"fix_{name}_pw"] = f"{w['wins']}-{w['ties']}-{w['losses']}"
        for lang in ("ur", "en"):
            out[f"fix_{name}_acc_{lang}"] = f"{f(pw[a][lang]['accuracy'])} vs {f(pw[b][lang]['accuracy'])}"
        chrf = comp["chrf++_difference"]
        out[f"fix_{name}_chrf_trur"] = f"{chrf['translation/ur']:+.1f}"
        out[f"fix_{name}_chrf_tren"] = f"{chrf['translation/en']:+.1f}"
        out[f"fix_{name}_ppl_ur"] = pct(comp["test_ppl_change"]["ur"], 0, True)
        out[f"fix_{name}_ppl_en"] = pct(comp["test_ppl_change"]["en"], 0, True)
    kp = r["knowledge_probe"]["models"]
    for tag, m in FIX_FACT_MODELS.items():
        for cond, lang, key in (("chat", "ur", "ur"), ("chat", "en", "en"), ("chat_cross", "ur", "xur"),
                                ("chat_cross", "en", "xen")):
            x = fact_cell(r, m, cond, lang)
            out[f"ff_{tag}_{key}"], out[f"ff_{tag}_{key}_ch"] = str(x["correct"]), f"{x['chance']:.0f}"
        out[f"ff_{tag}_choice_ur"] = pct(fact_cell(r, m, "choice", "ur")["accuracy"])
        out[f"ff_{tag}_kp_ur"] = str(kp[m]["correct"]["chat"]["ur"])
    own = rb["missing_sources"]["own_scrape"]
    cpt_ur = r["cpt_data"]["mixes"]["u75"]["urdu"]["tokens"]
    out.update({
        "cpt2_tokens": millions(run["train_tokens"], 0), "cpt2_ur_tokens": millions(data["urdu"]["tokens"], 0),
        "cpt2_x": f"{data['urdu']['tokens'] / cpt_ur:.0f}", "cpt2_lr": f"{run['lr']:g}",
        "cpt2_warmup": str(run["warmup_steps"]), "cpt2_steps": f"{run['steps']:,}",
        "cpt2_hours": f(run["runtime_hours"], 1), "cpt2_docs_share": pct(data["urdu"]["docs"] / data["a1_train_docs"]),
        "cpt2_en_docs": f"{data['english']['docs']:,}",
        "cpt2_en_worst": pct(run["val_en_worst"]["change"], 0, True),
        "cpt2_en_worst_tokens": millions(run["val_en_worst"]["step"] * run["global_batch_tokens"], 0),
        "cpt2_val_en_end": pct(run["val_ppl_final"]["en"] / run["val_ppl_start"]["en"] - 1, 1, True),
        "rb_base_ur": f(tp["base"]["test_ppl"]["ur"]), "rb_base_en": f(tp["base"]["test_ppl"]["en"]),
        "rb_cpt_ur": f(tp["cpt-u75"]["test_ppl"]["ur"]),
        "rb_cpt2_ur": f(tp["cpt2-u75"]["test_ppl"]["ur"]),
        "rb_cpt2_ur_change": pct(-tp["cpt2-u75"]["test_ppl_change"]["ur"], 0),
        "rb_cpt_ur_change": pct(-tp["cpt-u75"]["test_ppl_change"]["ur"], 0),
        "rb_cpt2_en_change": pct(tp["cpt2-u75"]["test_ppl_change"]["en"], 1, True),
        "rb_cpt_en_change": pct(tp["cpt-u75"]["test_ppl_change"]["en"], 1, True),
        "rb_exact": str(len(rb["exact_sources"])), "rb_missing_share": pct(own["share_of_bytes"], 1),
        "rb_docs": f"{sum(v['docs'] for v in rb['splits'].values()):,}",
        "rb_excluded": str(data["heldout"]["excluded_docs"]),
        "v4_pairs": f"{v4['sources']['bactrian_pairs']['kept']['train']:,}",
        "v4_examples": f"{v4['totals']['train']['examples']:,}",
    })
    return out


def t_criteria(r: dict[str, Any]) -> str:
    pw = r["judge_scores"]["pointwise"]
    rows = []
    for m in CHAT_MODELS:
        rows.append([NAMES[m], *[f(pw[m][lang][c]) for lang in LANGS for c in ("accuracy", "fluency", "instructions")]])
    head = ["Model", *[f"{LANGS[lang]} {c}" for lang in LANGS for c in ("acc.", "flu.", "instr.")]]
    return table(head, rows, "num")


def t_q2(r: dict[str, Any]) -> str:
    c = r["main"]["comparison"]
    if (c["first"], c["second"]) != (MAIN, DIRECT):
        raise SystemExit(f"results/q2_v5.json compares {c['first']} with {c['second']}, not {MAIN} with {DIRECT}")
    p, w = c["judge_overall_paired"], c["judge_pairwise"]
    rows = []
    for cell, label in (("all", "All 72 prompts"), ("ur", "Urdu (36)"), ("en", "English (36)"),
                        ("other", "Other than factual (54)"), ("other/ur", "Other than factual, Urdu (27)"),
                        ("factual", "Factual questions (18)"), ("qa/ur", "Urdu QA"),
                        ("summarization/ur", "Urdu summarization"), ("translation/ur", "Urdu translation"),
                        ("summarization/en", "English summarization")):
        x, y = p[cell], w[cell]
        rows.append([label, f"{x['mean_difference']:+.2f}", f"[{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]",
                     f"{x[f'{MAIN}_higher']} / {x['same']} / {x[f'{DIRECT}_higher']}", pval(x["sign_test_p"]),
                     f"{y['wins']} / {y['ties']} / {y['losses']}", pval(y["sign_test_p"])])
    return table(["Prompts", "Paired diff.", "95% CI", "Higher / same / lower", "p", "Pairwise W / T / L", "p"],
                 rows, "num")


def rsw(c: dict[str, int]) -> str:
    """A basics-probe cell as right / not sure / wrong."""
    return f"{c['right']} / {c['unsure']} / {c['wrong']}"


BASICS_MODELS = ("instruct", BEFORE, DIRECT, MAIN)


def t_basics(r: dict[str, Any]) -> str:
    """The basics probe (results/basics_probe.json): taught facts in a wording never trained on, facts never taught,
    questions about the model itself, and Wikidata facts kept out of training."""
    bp = r["basics_probe"]["models"]
    rows = []
    for m in BASICS_MODELS:
        s = bp[m]["summary"]
        fa, idn, fpc = s["facts"], s["identity"], s["fact_probe"]
        ident = {lang: idn["default_system"][lang]["right"] + idn["other_system"][lang]["right"] for lang in LANGS}
        name = f"<b>{NAMES[m]}</b>" if m == MAIN else NAMES[m]
        rows.append([name, f"{fa['taught']['ur']['right']} / {fa['taught']['en']['right']}",
                     rsw(fa["control"]["ur"]), str(fa["control_taught_answer"]["ur"]), f"{ident['ur']} / {ident['en']}",
                     rsw(s["unseen"]["all"]), rsw(fpc["not_stated"]["ur"]), rsw(fpc["not_stated"]["en"])])
    one = bp[MAIN]["summary"]
    n_id = {lang: one["identity"]["default_system"][lang]["n"] + one["identity"]["other_system"][lang]["n"] for lang in LANGS}
    return table(["Model", f"Taught facts (of {one['facts']['taught']['ur']['n']}), Urdu / English",
                  f"Facts never taught, Urdu (of {one['facts']['control']['ur']['n']})", "of them a taught answer",
                  f"About itself (of {n_id['ur']} / {n_id['en']}), Urdu / English",
                  f"Unseen Wikidata facts, Urdu (of {one['unseen']['all']['n']})",
                  f"Fact probe, Urdu (of {one['fact_probe']['not_stated']['ur']['n']})", "Fact probe, English"], rows,
                 "num wide1")


def basics_values(r: dict[str, Any]) -> dict[str, str]:
    """The numbers the text quotes about the basic facts: how they were taught (results/basics.json,
    sft_data_v5.json) and what the probe found (results/basics_probe.json)."""
    b, sd, bpf = r["basics"], r["sft_data_v5"], r["basics_probe"]
    bp = bpf["models"]
    out: dict[str, str] = {}
    for tag, m in (("ours", MAIN), ("direct", DIRECT), ("before", BEFORE), ("instruct", "instruct")):
        s = bp[m]["summary"]
        fa = s["facts"]
        for lang in LANGS:
            out[f"bp_{tag}_taught_{lang}"] = str(fa["taught"][lang]["right"])
            out[f"bp_{tag}_ineval_{lang}"] = str(fa["taught_in_eval"][lang]["right"])
            out[f"bp_{tag}_control_{lang}"] = rsw(fa["control"][lang])
            out[f"bp_{tag}_control_right_{lang}"] = str(fa["control"][lang]["right"])
            out[f"bp_{tag}_control_unsure_{lang}"] = str(fa["control"][lang]["unsure"])
            out[f"bp_{tag}_control_wrong_{lang}"] = str(fa["control"][lang]["wrong"])
            out[f"bp_{tag}_control_taught_{lang}"] = str(fa["control_taught_answer"][lang])
            out[f"bp_{tag}_id_{lang}"] = str(s["identity"]["default_system"][lang]["right"]
                                             + s["identity"]["other_system"][lang]["right"])
            out[f"bp_{tag}_id_default_{lang}"] = str(s["identity"]["default_system"][lang]["right"])
            out[f"bp_{tag}_id_other_{lang}"] = str(s["identity"]["other_system"][lang]["right"])
            x = s["fact_probe"]["not_stated"][lang]
            out[f"bp_{tag}_fp_{lang}"] = rsw(x)
            for k in ("right", "unsure", "wrong"):
                out[f"bp_{tag}_fp_{k}_{lang}"] = str(x[k])
            for part in ("trained_relations", "unseen_relations"):
                y = s["fact_probe"][part][lang]
                out[f"bp_{tag}_fp_{part.split('_')[0]}_{lang}"] = rsw(y)
        for label, c in s["unseen"].items():
            for k in ("n", "right", "unsure", "wrong"):
                out[f"bp_{tag}_unseen_{label}_{k}"] = str(c[k])
        out[f"bp_{tag}_eval_unsure"] = str(s["eval_replies"]["unsure"])
    one = bp[MAIN]["summary"]
    wrong_groups = {g: c["ur"]["wrong"] + c["ur"]["unsure"] for g, c in one["facts"]["by_group"].items() if g != "control"}
    sp = sd["system_prompts"]
    src = sd["sources"]
    rejected: dict[str, int] = {}
    for s_ in src.values():
        for k, v_ in s_["rejected"].items():
            rejected[k] = rejected.get(k, 0) + v_
    out.update({
        "bp_taught": str(b["facts"]["taught"]), "bp_controls": str(b["facts"]["controls"]),
        "bp_ineval_n": str(one["facts"]["taught_in_eval"]["ur"]["n"]),
        "bp_ur_times": str(b["facts"]["urdu_exposures"]), "bp_en_times": str(b["facts"]["english_exposures"]),
        "bp_id_intents": str(b["identity"]["intents"]),
        "bp_id_n_ur": str(one["identity"]["default_system"]["ur"]["n"] + one["identity"]["other_system"]["ur"]["n"]),
        "bp_id_n_en": str(one["identity"]["default_system"]["en"]["n"] + one["identity"]["other_system"]["en"]["n"]),
        "bp_id_default_n_ur": str(one["identity"]["default_system"]["ur"]["n"]),
        "bp_id_default_n_en": str(one["identity"]["default_system"]["en"]["n"]),
        "bp_id_other_n_ur": str(one["identity"]["other_system"]["ur"]["n"]),
        "bp_id_other_n_en": str(one["identity"]["other_system"]["en"]["n"]),
        "bp_system_test": str(bpf["probe"]["system_prompts"]),
        "bp_repeat_facts": f"{b['facts_repeat']['facts']:,}", "bp_repeat_pairs": str(b["facts_repeat"]["urdu_pairs_added"]),
        "bp_unsure_train": f"{b['unsure']['train']['unsure unknown']:,}",
        "bp_known_train": f"{b['unsure']['train'].get('unsure known', 0):,}",
        "bp_unseen_n": str(one["unseen"]["all"]["n"]),
        "bp_fp_n": str(one["fact_probe"]["not_stated"]["ur"]["n"]),
        "bp_fp_stated": str(len(one["fact_probe"]["stated"])),
        "bp_worst_group": max(wrong_groups, key=wrong_groups.get),
        "v5_basics": f"{src['basics']['kept']['train']:,}", "v5_identity": f"{src['identity']['kept']['train']:,}",
        "v5_repeat": f"{src['facts_repeat']['kept']['train']:,}", "v5_unsure": f"{src['unsure']['kept']['train']:,}",
        "v5_system_prompts": str(sp["prompts"]), "v5_system_share": pct(sp["share"]),
        "v5_system_examples": f"{sp['examples']:,}",
        "v5_eval_fact": f"{rejected.get('eval_fact', 0):,}", "v5_probe_fact": f"{rejected.get('probe_fact', 0):,}",
        "t_basics": t_basics(r),
    })
    return out


def check_control_quotes(r: dict[str, Any]) -> None:
    """The replies Section 4.4 quotes are still the final model's, and still wrong."""
    recs = {(x["id"], x["lang"]): x for x in r["basics_probe"]["models"][MAIN]["records"] if x["part"] == "facts"}
    for fact, name in CONTROL_QUOTES.items():
        x = recs[(fact, "ur")]
        if x["taught"] or x["verdict"] != "wrong" or name not in x["reply"]:
            raise SystemExit(f"results/basics_probe.json: the reply to {fact} is no longer the one the report quotes")


def check_claims(r: dict[str, Any]) -> None:
    """What the text states in words, not in numbers: the build stops if the results no longer say it."""
    pw, bp = r["judge_scores"]["pointwise"], r["basics_probe"]["models"]
    paired = r["main"]["comparison"]["judge_overall_paired"]
    v5 = r["q2_pairs_v5"]["comparison"]["judge_overall_paired"]
    ours, before = bp[MAIN]["summary"], bp[BEFORE]["summary"]
    en = {m: pw[m]["other/en"]["overall"] for m in CHAT_MODELS}
    claims = {
        "the final model is the strongest on Urdu": pw[MAIN]["ur"]["overall"] > max(pw[m]["ur"]["overall"]
                                                                                 for m in CHAT_MODELS if m != MAIN),
        "it is behind Instruct on English without the factual questions": en[MAIN] < en["instruct"],
        "the gap to Instruct is in English summaries":
            pw[MAIN]["summarization/en"]["overall"] < pw["instruct"]["summarization/en"]["overall"]
            and pw[MAIN]["translation/en"]["overall"] >= pw["instruct"]["translation/en"]["overall"],
        "Q2: yes for Urdu": paired["ur"]["ci95"][0] > 0 and paired["other/ur"]["ci95"][0] > 0,
        "Q2: no difference for English": paired["en"]["ci95"][0] <= 0 <= paired["en"]["ci95"][1],
        "v5 against v3: unchanged on the other prompts": v5["other"]["ci95"][0] <= 0 <= v5["other"]["ci95"][1],
        "v5 against v3: the factual questions rise": v5["factual"]["ci95"][0] > 0,
        "both our models are between base and Instruct on the other English prompts":
            en["base"] < min(en[MAIN], en[DIRECT]) and max(en[MAIN], en[DIRECT]) < en["instruct"],
        "wrong answers fall where declining was practised":
            ours["unseen"]["all"]["wrong"] < before["unseen"]["all"]["wrong"]
            and ours["fact_probe"]["not_stated"]["ur"]["wrong"] < before["fact_probe"]["not_stated"]["ur"]["wrong"],
        "English fact-probe answers fall": ours["fact_probe"]["not_stated"]["en"]["right"]
            < before["fact_probe"]["not_stated"]["en"]["right"],
        "SFT alone learns fewer taught facts in Urdu": bp[DIRECT]["summary"]["facts"]["taught"]["ur"]["right"]
            < ours["facts"]["taught"]["ur"]["right"],
    }
    wrong = [text for text, holds in claims.items() if not holds]
    if wrong:
        raise SystemExit(f"the report's text no longer matches the results: {wrong}")


def example_block(r: dict[str, Any], key: str) -> str:
    iid, models = EXAMPLES[key]
    prompt = r["prompts"][iid]
    parts = [f'<div class="ex"><div class="ex-head">Prompt <code>{esc(iid)}</code> '
             f'({TASKS[prompt["task"]]}, {LANGS[prompt["lang"]]}): {esc(GLOSS[(iid, "prompt")])}</div>']
    if (iid, "reference") in GLOSS:
        parts.append(f'<div class="ex-row"><span class="who">Reference</span> <span class="gloss">'
                     f'{esc(GLOSS[(iid, "reference")])}</span></div>')
    for m in models:
        text = r["replies"][m][iid]["output"].strip().replace("\n", " ")
        if len(text) > EXAMPLE_CHARS.get(key, 150):
            text = text[:EXAMPLE_CHARS.get(key, 150)].rsplit(" ", 1)[0] + " \u2026"
        parts.append(f'<div class="ex-row"><span class="who">{SHORT[m]}</span> <span class="reply" dir="auto">'
                     f'{esc(text)}</span><br><span class="gloss">{esc(GLOSS[(iid, m)])}</span></div>')
    return "\n".join(parts) + "</div>"


# ---------------------------------------------------------------- values for the template

def instruct_en_on_tr_ur(am: dict[str, Any]) -> str:
    """How many of Instruct's English replies to Urdu prompts are translation requests, as a phrase."""
    lang = am["models"]["instruct"]["language"]
    total, tr = lang["ur"]["buckets"]["en"], lang["translation/ur"]["buckets"]["en"]
    if tr == total:
        return f"all of them requests to translate into Urdu ({tr} of the 12)"
    return f"{tr} of them requests to translate into Urdu (of 12)"

def fact_values(r: dict[str, Any]) -> dict[str, str]:
    """The numbers the text quotes from the two fact probes (results/knowledge_probe.json, results/fact_probe.json)
    about the models that no SFT data taught the eval's facts: every model of Table 10 but the final one."""
    fp, kp = r["fact_probe"], r["knowledge_probe"]["models"]
    untaught = [m for m in FACT_MODELS if m != MAIN]       # the final model is taught the eval's nine facts
    s = {m: fp["models"][m]["summary"] for m in untaught}
    chat = [m for m in untaught if m != CPT]               # the CPT-only model does not follow the chat format
    ur_chat = [s[m]["chat"]["ur"]["all"] for m in chat]
    choice_ur = [s[m]["choice"]["ur"]["all"]["accuracy"] for m in untaught]
    return {
        "fp_n": str(fp["items"]["n"]),
        "fp_ur_min": str(min(c["correct"] for c in ur_chat)),
        "fp_ur_max": str(max(c["correct"] for c in ur_chat)),
        "fp_ur_chance_max": f"{max(c['chance'] for c in ur_chat):.0f}",
        "fp_en_min": str(min(s[m]["chat"]["en"]["all"]["correct"] for m in chat)),
        "fp_en_max": str(max(s[m]["chat"]["en"]["all"]["correct"] for m in chat)),
        "fp_en_chance_max": f"{max(s[m]['chat']['en']['all']['chance'] for m in chat):.0f}",
        "fp_cpt_fewshot_en": str(s[CPT]["fewshot"]["en"]["all"]["correct"]),
        "fp_cpt_fewshot_ur": str(s[CPT]["fewshot"]["ur"]["all"]["correct"]),
        "fp_cpt_fewshot_ur_chance": f"{s[CPT]['fewshot']['ur']['all']['chance']:.0f}",
        "fp_choice_ur_min": pct(min(choice_ur)), "fp_choice_ur_max": pct(max(choice_ur)),
        "fp_choice_en_min": pct(min(s[m]["choice"]["en"]["all"]["accuracy"] for m in untaught)),
        "kp_en_min": str(min(kp[m]["correct"]["chat"]["en"] for m in untaught)),
        "kp_en_max": str(max(kp[m]["correct"]["chat"]["en"] for m in untaught)),
        "kp_ur": (lambda n: "none" if n == 0 else f"at most {n}")(max(kp[m]["correct"]["chat"]["ur"] for m in untaught)),
        "kp_fewshot_en_base": str(kp["base"]["correct"]["fewshot"]["en"]),
    }


def ci(x: dict[str, Any]) -> str:
    return f"[{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]"


def values(r: dict[str, Any], ex: dict[str, Any]) -> dict[str, str]:
    a1, rep, cd, sd, ep = r["a1_audit"], r["english_replay"], r["cpt_data"], r["sft_data_v5"], r["eval_prompts"]
    q1, main, am, js = r["q1"], r["main"], r["auto_metrics"], r["judge_scores"]
    tr, checks = a1["splits"]["train"], a1["splits"]["train"]["checks"]
    models, comp = main["models"], main["comparison"]
    if (comp["first"], comp["second"]) != (MAIN, DIRECT):
        raise SystemExit(f"results/q2_v5.json compares {comp['first']} with {comp['second']}, not {MAIN} with {DIRECT}")
    check_control_quotes(r)
    check_claims(r)
    chosen = q1["runs"][q1["choice"]["mix"]]
    u100 = q1["runs"]["u100"]
    pw = js["pointwise"]
    paired, pairwise = comp["judge_overall_paired"], comp["judge_pairwise"]
    rejected: dict[str, int] = {}
    for s in sd["sources"].values():
        for k, n in s["rejected"].items():
            rejected[k] = rejected.get(k, 0) + n
    scripts = ex["urdu_prompt_replies_by_script"]
    ours, direct = models[MAIN], models[DIRECT]
    v: dict[str, Any] = {
        "authors": AUTHORS, "course": COURSE, "date": date.today().strftime("%B %Y"),
        "a1_docs": f"{tr['docs'] + a1['splits']['val']['docs'] + a1['splits']['test']['docs']:,}",
        "a1_train_docs": f"{tr['docs']:,}", "a1_train_mb": f"{tr['bytes'] / 1e6:,.0f}",
        "a1_words": millions(tr["words"]), "a1_heldout_docs": f"{a1['splits']['val']['docs']:,}",
        "a1_latin": pct(tr["latin_letter_share"], 1), "a1_html_docs": f"{checks['html_tag']['docs']:,}",
        "a1_repl_docs": f"{checks['replacement_char']['docs']:,}", "a1_dups": f"{tr['exact_duplicate_docs']:,}",
        "a1_cross": f"{sum(a1['cross_split_duplicates'].values()):,}",
        "a1_bpt": f(a1["qwen_tokenizer"]["urdu"]["bytes_per_token"]),
        "a1_tpw": f(a1["qwen_tokenizer"]["urdu"]["tokens_per_word"]),
        "a1_tokens": millions(a1["qwen_tokenizer"]["estimated_tokens"]["train"], 0),
        "budget": millions(cd["budget"], 0), "replay_dumps": str(rep["dumps"]),
        "replay_mb": f"{rep['parts']['train']['bytes'] / 1e6:,.0f}", "replay_licence": esc(rep["licence"]),
        "heldout_tokens": millions(cd["heldout"]["test_ur"]["tokens"], 0),
        "sft_examples": f"{sd['totals']['train']['examples']:,}", "sft_tokens": millions(sd["totals"]["train"]["tokens"], 2),
        "sft_val": f"{sd['totals']['val']['examples']:,}",
        "sft_ur_share": pct(sd["totals"]["train"]["urdu_share_tokens"]),
        "sft_multi": f"{sd['totals']['train']['multi_turn']:,}",
        "sft_ngram": str(sd["decontamination"]["eval"]["n"]),
        "sft_eval_overlap": f"{rejected.get('eval_overlap', 0):,}",
        "sft_heldout_overlap": f"{rejected.get('heldout_overlap', 0):,}",
        "sft_sources": str(len(sd["sources"])),
        "eval_n": str(ep["items"]), "eval_per_cell": str(ep["filters"]["per_cell"]),
        "eval_factual": str(pw[MAIN]["factual"]["n"]), "eval_other": str(pw[MAIN]["other"]["n"]),
        "eval_other_lang": str(pw[MAIN]["other/ur"]["n"]),
        "q1_rule": esc(q1["choice"]["rule"]), "q1_mix": q1["choice"]["mix"],
        "q1_share": pct(chosen["urdu_share"]),
        "q1_ur_change": pct(-chosen["test_ppl_change"]["ur"], 0),
        "q1_en_change": pct(chosen["test_ppl_change"]["en"], 1, True),
        "u100_ur_change": pct(-u100["test_ppl_change"]["ur"], 0),
        "u100_en_change": pct(u100["test_ppl_change"]["en"], 1, True),
        "u100_vs_u75": pct(1 - u100["test_ppl"]["ur"] / chosen["test_ppl"]["ur"], 1),
        "q1_base_ur": f(q1["reference"]["base"]["ur"]),
        "base_ur": f(models["base"]["test_ppl"]["ur"]), "base_en": f(models["base"]["test_ppl"]["en"]),
        "ours_ur": f(ours["test_ppl"]["ur"]), "ours_en": f(ours["test_ppl"]["en"]),
        "direct_ur": f(direct["test_ppl"]["ur"]), "direct_en": f(direct["test_ppl"]["en"]),
        "cpt_ur": f(models[CPT]["test_ppl"]["ur"]), "cpt_en": f(models[CPT]["test_ppl"]["en"]),
        "cpt_ur_change": pct(-models[CPT]["test_ppl_change"]["ur"], 0),
        "cpt_en_change": pct(models[CPT]["test_ppl_change"]["en"], 1, True),
        "ours_ur_change": pct(-ours["test_ppl_change"]["ur"], 0),
        "ours_en_change": pct(ours["test_ppl_change"]["en"], 0, True),
        "direct_en_change": pct(direct["test_ppl_change"]["en"], 0, True),
        "ours_vs_direct_ur": pct(-comp["test_ppl_change"]["ur"], 0),
        "judge_model": esc(main["control"]["judge"]["model"].split("@")[0]),
        "acc_ur_max": f(max(pw[m]["ur"]["accuracy"] for m in CHAT_MODELS)),
        "ours_lang_ur": pct(ours["in_language_rate"]["ur"]), "ours_lang_en": pct(ours["in_language_rate"]["en"]),
        "direct_lang_ur": pct(direct["in_language_rate"]["ur"]),
        "instruct_lang_ur": pct(models["instruct"]["in_language_rate"]["ur"]),
        "base_lang_ur": pct(models["base"]["in_language_rate"]["ur"]),
        "instruct_en_on_ur": str(am["models"]["instruct"]["language"]["ur"]["buckets"]["en"]),
        "instruct_en_on_tr_ur": instruct_en_on_tr_ur(am),
        "base_gurmukhi": str(scripts["base"]["gurmukhi"]),
        "pw_wins": str(pairwise["all"]["wins"]), "pw_ties": str(pairwise["all"]["ties"]),
        "pw_losses": str(pairwise["all"]["losses"]), "pw_p": peq(pairwise["all"]["sign_test_p"]),
        "pw_ur": f"{pairwise['ur']['wins']}-{pairwise['ur']['ties']}-{pairwise['ur']['losses']}",
        "pw_ur_p": peq(pairwise["ur"]["sign_test_p"]),
        "pw_other_ur": f"{pairwise['other/ur']['wins']}-{pairwise['other/ur']['ties']}-{pairwise['other/ur']['losses']}",
        "pw_other_ur_p": peq(pairwise["other/ur"]["sign_test_p"]),
        "pw_agree": pct(pairwise["all"]["order_agreement_rate"]),
        "pw_sum_agree": pct(pairwise["summarization"]["order_agreement_rate"]),
        "val_ur_ours": f(main["sft"][MAIN]["final_val_loss"]["ur"], 3),
        "val_ur_direct": f(main["sft"][DIRECT]["final_val_loss"]["ur"], 3),
        "val_en_ours": f(main["sft"][MAIN]["final_val_loss"]["en"], 3),
        "val_en_direct": f(main["sft"][DIRECT]["final_val_loss"]["en"], 3),
        "sft_steps": f"{main['sft'][MAIN]['steps']:,}", "sft_hours": f(main["sft"][MAIN]["runtime_hours"], 1),
        "v1_ur_gain": f"{r['q2']['comparison']['judge_overall_paired']['ur']['mean_difference']:+.2f}",
        "v1_ur_gain_ci": ci(r["q2"]["comparison"]["judge_overall_paired"]["ur"]),
        "v1_en_change": pct(r["q2"]["models"]["cpt-sft"]["test_ppl_change"]["en"], 0, True),
        "t_cpt_data": t_cpt_data(r), "t_sft_sources": t_sft_sources(r), "t_hparams": t_hparams(r), "t_q1": t_q1(r),
        "t_main": t_main(r), "t_criteria": t_criteria(r), "t_q2": t_q2(r), "t_facts": t_facts(r),
        "t_history": t_history(r),
        **fact_values(r), **version_values(r), **fix_values(r), **basics_values(r),
        **{f"ex_{k}": example_block(r, k) for k in EXAMPLES},
    }
    # The judge's scores of the four chat models, per cell: $<model>_<cell>, e.g. $ours_judge_ur, $instruct_other_ur
    for tag, m in (("ours", MAIN), ("direct", DIRECT), ("instruct", "instruct"), ("base", "base")):
        j = pw[m]
        v[f"{tag}_all"] = f(j["all"]["overall"])
        for lang in LANGS:
            v[f"{tag}_judge_{lang}"] = f(j[lang]["overall"])
            v[f"{tag}_other_{lang}"] = f(j[f"other/{lang}"]["overall"])
            v[f"{tag}_factual_{lang}"] = f(j[f"factual/{lang}"]["overall"])
            v[f"{tag}_acc_{lang}"], v[f"{tag}_flu_{lang}"] = f(j[lang]["accuracy"]), f(j[lang]["fluency"])
            v[f"{tag}_ins_{lang}"] = f(j[lang]["instructions"])
            v[f"{tag}_other_acc_{lang}"] = f(j[f"other/{lang}"]["accuracy"])
            for task, short in (("qa", "qa"), ("summarization", "sum"), ("translation", "tr")):
                v[f"{tag}_{short}_{lang}"] = f(j[f"{task}/{lang}"]["overall"])
                if task != "qa":
                    v[f"chrf_{short}_{lang}_{tag}"] = f(models[m]["chrf++"][f"{task}/{lang}"], 1)
        v[f"{tag}_other"] = f(j["other"]["overall"])
        v[f"hall_{tag}"] = pct(models[m]["hallucination"]["without_translation"])
        v[f"{tag}_limit"] = str(models[m]["hit_token_limit"]["all"])
        v[f"{tag}_sum_en_ins"] = f(j["summarization/en"]["instructions"])
        v[f"{tag}_factual"] = f(j["factual"]["overall"])
    # Q2 on the final pair: the judge's paired difference per cell
    for cell, tag in (("all", "all"), ("ur", "ur"), ("en", "en"), ("other", "other"), ("other/ur", "other_ur"),
                      ("other/en", "other_en"), ("factual", "factual"), ("factual/ur", "factual_ur"),
                      ("summarization/ur", "sum_ur"), ("translation/ur", "tr_ur"), ("qa/ur", "qa_ur")):
        x = paired[cell]
        v[f"d_{tag}"], v[f"d_{tag}_ci"] = f"{x['mean_difference']:+.2f}", ci(x)
        v[f"d_{tag}_p"] = peq(x["sign_test_p"])
    v["ours_limit_word"] = "None" if ours["hit_token_limit"]["all"] == 0 else v["ours_limit"]
    return {k: str(x) for k, x in v.items()}


# ---------------------------------------------------------------- build

def render(template: Path, vals: dict[str, str]) -> str:
    return string.Template(template.read_text(encoding="utf-8")).substitute(vals)


def print_pdf(chrome: str, html_path: Path, pdf_path: Path) -> None:
    """Prints with headless Chrome, using a throwaway profile so nothing is left in the repository."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="report-chrome-") as profile:
        cmd = [chrome, "--headless=new", "--disable-gpu", "--no-first-run", "--no-pdf-header-footer",
               f"--user-data-dir={profile}", f"--print-to-pdf={pdf_path}", html_path.as_uri()]
        subprocess.run(cmd, check=True, capture_output=True, timeout=180)


def pdf_pages(pdf_path: Path) -> int:
    import re
    return len(re.findall(rb"/Type\s*/Page[^s]", pdf_path.read_bytes()))


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    r = load(args.results)
    ex = extras(r, args.results)
    figs = args.out_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    style()
    fig_cpt(r, figs / "cpt_curves.svg")
    fig_sft(r, figs / "sft_curves.svg")
    fig_judge(r, figs / "judge_scores.svg")
    html_path = args.out_dir / "report.html"
    html_path.write_text(render(args.template, values(r, ex)), encoding="utf-8")
    out = {"html": str(html_path)}
    if not args.no_pdf:
        pdf_path = args.out_dir / "report.pdf"
        print_pdf(args.chrome, html_path, pdf_path)
        out.update(pdf=str(pdf_path), pages=pdf_pages(pdf_path))
    log.info("%s", out)
    return out


if __name__ == "__main__":
    main()
