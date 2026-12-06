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
AUTHORS = "Noor Fatima"
COURSE = "CS 417 semester project, NUST SEECS"

CHAT_MODELS = ("base", "instruct", "sft-direct", "cpt-sft")
NAMES = {"base": "Qwen2.5-0.5B (base)", "instruct": "Qwen2.5-0.5B-Instruct", "cpt-u75": "CPT only (u75)",
         "sft-direct": "SFT only", "cpt-sft": "CPT + SFT (ours)"}
SHORT = {"base": "Base", "instruct": "Instruct", "sft-direct": "SFT only", "cpt-sft": "CPT + SFT"}
TASKS = {"qa": "QA", "summarization": "Summarization", "translation": "Translation"}
LANGS = {"ur": "Urdu", "en": "English"}

# Chart colours (the dataviz reference palette, validated): categorical slots 1-4 in fixed order, one per model;
# an ordinal blue ramp for the CPT mixes (Urdu share is ordered); ink, grid and axis from the same system.
COLOR = {"cpt-sft": "#257de0", "sft-direct": "#f47230", "instruct": "#00b894", "base": "#f2a600"}
MIX_COLOR = {"u50": "#84b9f3", "u75": "#257de0", "u100": "#0f4a96"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# Example replies shown in the failure analysis: (prompt id, models). The English glosses are ours.
EXAMPLES = {
    "facts": ("qa-ur-02", ("cpt-sft", "sft-direct", "instruct")),
    "script": ("tr-ur-test-en-news_pa.52742-58", ("base", "instruct")),
    "loop": ("qa-ur-11", ("cpt-sft",)),
    "summary": ("sum-ur-150326_usa_oklahoma_tornado_sh", ("cpt-sft", "sft-direct")),
}
GLOSS = {
    ("qa-ur-02", "prompt"): "What is the national language of Pakistan?",
    ("qa-ur-02", "reference"): "Urdu.",
    ("qa-ur-02", "cpt-sft"): "The national language of Pakistan is Punjabi.",
    ("qa-ur-02", "sft-direct"): "The national language of Pakistan is Urdu.",
    ("qa-ur-02", "instruct"): "Repeats the question, then drifts into Persian grammar and an unrelated numbered list.",
    ("tr-ur-test-en-news_pa.52742-58", "prompt"): "Translate the following English text into Urdu: “The "
        "Securities and Exchange Commission begrudgingly approved exchange-traded funds that directly hold "
        "bitcoin…”",
    ("tr-ur-test-en-news_pa.52742-58", "base"): "Gurmukhi (Punjabi) script, not Urdu; a phrase repeated to the "
        "token limit.",
    ("tr-ur-test-en-news_pa.52742-58", "instruct"): "An English paraphrase of the source instead of an Urdu "
        "translation.",
    ("qa-ur-11", "prompt"): "What is the difference between weather and climate?",
    ("qa-ur-11", "cpt-sft"): "“Weather and climate are both used for different animals.” Then a list "
        "whose first item degenerates into one word (“heat”) repeated until the 512-token limit.",
    ("sum-ur-150326_usa_oklahoma_tornado_sh", "prompt"): "Summarize in one or two sentences: a news article on "
        "tornadoes in Oklahoma and Arkansas, one death in Tulsa.",
    ("sum-ur-150326_usa_oklahoma_tornado_sh", "reference"): "At least one person was killed and several injured "
        "by a tornado in Tulsa, Oklahoma.",
    ("sum-ur-150326_usa_oklahoma_tornado_sh", "cpt-sft"): "Near an area of a large city in America, tornadoes "
        "were seen in Arkansas as well as Oklahoma, but no injuries were reported there. (Mostly the article's "
        "first sentence, nearly word for word: accurate, but it misses the death in Tulsa.)",
    ("sum-ur-150326_usa_oklahoma_tornado_sh", "sft-direct"): "In the polar city of Arkansas in America, a few "
        "people were killed by a tornado after 25 years. (“Polar city” and “25 years” are "
        "invented.)",
}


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
             "judge_scores")
    r = {n: read_json(results / f"{n}.json") for n in names}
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
    return "-" if x is None else f"{x:.2f}"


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
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.95), constrained_layout=True)
    panels = [("train_loss", "(a) CPT train loss (smoothed)", None), ("val_ur_ppl", "(b) Urdu validation PPL", "ur"),
              ("val_en_ppl", "(c) English validation PPL", "en")]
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
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper right", ncol=3, handlelength=1.4)
    fig.savefig(path)
    plt.close(fig)


def fig_sft(r: dict[str, Any], path: Path) -> None:
    import matplotlib.pyplot as plt
    curves = r["q2"]["curves"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.85), constrained_layout=True)
    for run in ("sft-direct", "cpt-sft"):
        xs, ys = series(curves[run], "train_loss")
        axes[0].plot(xs, ema(ys), color=COLOR[run], label=NAMES[run])
        for lang, dash in (("ur", "-"), ("en", (0, (3, 2)))):
            xs, ys = series(curves[run], f"val_{lang}_loss")
            axes[1].plot(xs, ys, color=COLOR[run], linestyle=dash, marker="o", markersize=2.2)
            if lang == "ur":
                end_label(axes[1], xs, ys, f"Urdu, {SHORT[run]}", dy=-3.5 if run == "cpt-sft" else 3.5)
            elif run == "cpt-sft":          # the two English curves end on the same value
                end_label(axes[1], xs, ys, "English, both", dy=3)
    axes[0].set_title("(a) SFT train loss (smoothed)")
    axes[1].set_title("(b) SFT validation loss (solid: Urdu, dashed: English)")
    for ax in axes:
        ax.set_xlabel("step")
    axes[1].set_xlim(right=axes[1].get_xlim()[1] * 1.22)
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
    fig, ax = plt.subplots(figsize=(7.0, 2.35), constrained_layout=True)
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
    return table(["Mix", "Urdu share", "Urdu tokens", "English tokens", "Total", "Documents"], rows, "num")


def t_sft_sources(r: dict[str, Any]) -> str:
    rows = []
    for name, s in r["sft_data"]["sources"].items():
        rows.append([f"{esc(s['repo'])} <span class='muted'>{esc(name)}</span>", s["group"], esc(s["license"]),
                     f"{s['kept']['train']:,}", millions(s["tokens"]["total"], 2), esc(s["made_by"].split(";")[0])])
    tot = r["sft_data"]["totals"]["train"]
    rows.append(["<b>Total</b>", "", "", f"<b>{tot['examples']:,}</b>", f"<b>{millions(tot['tokens'], 2)}</b>", ""])
    return table(["Source", "Lang.", "Licence", "Train ex.", "Tokens", "How it was made"], rows, "sources")


def t_hparams(r: dict[str, Any]) -> str:
    c, s = r["q1"]["control"]["fixed_args"], r["q2"]["control"]["fixed_args"]
    u75, sft = r["q1"]["runs"][r["q1"]["choice"]["mix"]], r["q2"]["sft"]["cpt-sft"]
    rows = [
        ["Method", "LoRA on all attention and MLP projections", "LoRA, same modules, + embedding rows of "
         "<code>&lt;|im_start|&gt;</code>, <code>&lt;|im_end|&gt;</code>"],
        ["LoRA rank / alpha / dropout", f"{c['lora_r']} / {c['lora_alpha']} / {c['lora_dropout']}",
         f"{s['lora_r']} / {s['lora_alpha']} / {s['lora_dropout']}"],
        ["Objective", "next-token prediction on packed 1,024-token blocks", "loss on assistant turns only (ChatML)"],
        ["Batch", f"{c['global_batch_tokens']:,} tokens per step", f"{s['global_batch']} conversations per step "
         f"(max {s['max_length']:,} tokens)"],
        ["Steps / data", f"{u75['steps']} steps, {millions(u75['train_tokens'])} tokens (1 epoch)",
         f"{sft['steps']:,} steps, {s['epochs']:g} epochs ({millions(sft['train_tokens_seen'])} tokens)"],
        ["Learning rate", f"{c['lr']:g}, {pct(c['warmup_frac'])} warmup, weight decay {c['weight_decay']:g}",
         f"{s['lr']:g}, {pct(s['warmup_frac'])} warmup, weight decay {s['weight_decay']:g}"],
        ["Precision, hardware", f"{u75['precision']} autocast, 2 x T4 (Kaggle)", f"{sft['precision']} autocast, "
         "2 x T4 (Kaggle)"],
        ["Throughput, time", f"{u75['train_tokens_per_second']:,.0f} tokens/s, {u75['runtime_hours']:.1f} h per run",
         f"{sft['train_tokens_per_second']:,.0f} tokens/s, {sft['runtime_hours']:.1f} h per run"],
        ["Seed", str(c["seed"]), str(s["seed"])],
    ]
    return table(["", "CPT", "SFT"], rows, "hp")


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
    q = r["q2"]["models"]
    rows = []
    for m in ("base", "instruct", "cpt-u75", "sft-direct", "cpt-sft"):
        x = q[m]
        j = x.get("judge")
        cells = [f(j[c]["overall"]) if j else "-" for c in ("ur", "en")]
        lang = pct(x["in_language_rate"]["ur"]) if "in_language_rate" in x else "-"
        lang_en = pct(x["in_language_rate"]["en"]) if "in_language_rate" in x else "-"
        limit = str(x["hit_token_limit"]["all"]) if "hit_token_limit" in x else "-"
        name = f"<b>{NAMES[m]}</b>" if m == "cpt-sft" else NAMES[m]
        rows.append([name, f(x["test_ppl"]["ur"]), f(x["test_ppl"]["en"]), *cells, lang, lang_en, limit])
    return table(["Model", "Urdu PPL", "English PPL", "Judge Urdu", "Judge English", "In language (Urdu)",
                  "In language (English)", "Hit 512-token limit"], rows, "num")


def t_criteria(r: dict[str, Any]) -> str:
    pw = r["judge_scores"]["pointwise"]
    rows = []
    for m in CHAT_MODELS:
        rows.append([NAMES[m], *[f(pw[m][lang][c]) for lang in LANGS for c in ("accuracy", "fluency", "instructions")]])
    head = ["Model", *[f"{LANGS[lang]} {c}" for lang in LANGS for c in ("acc.", "flu.", "instr.")]]
    return table(head, rows, "num")


def t_q2(r: dict[str, Any]) -> str:
    c = r["q2"]["comparison"]
    p, w = c["judge_overall_paired"], c["judge_pairwise"]
    rows = []
    for cell, label in (("all", "All 72 prompts"), ("ur", "Urdu"), ("en", "English"), ("qa/ur", "Urdu QA"),
                        ("summarization/ur", "Urdu summarization"), ("translation/ur", "Urdu translation"),
                        ("summarization/en", "English summarization")):
        x, y = p[cell], w[cell]
        rows.append([label, f"{x['mean_difference']:+.2f}", f"[{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]",
                     f"{x['cpt-sft_higher']} / {x['same']} / {x['sft-direct_higher']}", pval(x["sign_test_p"]),
                     f"{y['wins']} / {y['ties']} / {y['losses']}", pval(y["sign_test_p"])])
    return table(["Prompts", "Paired diff.", "95% CI", "Higher / same / lower", "p", "Pairwise W / T / L", "p"],
                 rows, "num")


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
        if len(text) > 170:
            text = text[:170].rsplit(" ", 1)[0] + " …"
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

def values(r: dict[str, Any], ex: dict[str, Any]) -> dict[str, str]:
    a1, rep, cd, sd, ep = r["a1_audit"], r["english_replay"], r["cpt_data"], r["sft_data"], r["eval_prompts"]
    q1, q2, am, js = r["q1"], r["q2"], r["auto_metrics"], r["judge_scores"]
    tr, checks = a1["splits"]["train"], a1["splits"]["train"]["checks"]
    models, comp = q2["models"], q2["comparison"]
    chosen = q1["runs"][q1["choice"]["mix"]]
    u100 = q1["runs"]["u100"]
    pw = js["pointwise"]
    paired = comp["judge_overall_paired"]
    rejected = {}
    for s in sd["sources"].values():
        for k, v in s["rejected"].items():
            rejected[k] = rejected.get(k, 0) + v
    scripts = ex["urdu_prompt_replies_by_script"]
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
        "eval_n": str(ep["items"]), "eval_per_cell": str(ep["filters"]["per_cell"]),
        "q1_rule": esc(q1["choice"]["rule"]), "q1_mix": q1["choice"]["mix"],
        "q1_share": pct(chosen["urdu_share"]),
        "q1_ur_change": pct(-chosen["test_ppl_change"]["ur"], 0),
        "q1_en_change": pct(chosen["test_ppl_change"]["en"], 1, True),
        "u100_ur_change": pct(-u100["test_ppl_change"]["ur"], 0),
        "u100_en_change": pct(u100["test_ppl_change"]["en"], 1, True),
        "u100_vs_u75": pct(1 - u100["test_ppl"]["ur"] / chosen["test_ppl"]["ur"], 1),
        "base_ur": f(models["base"]["test_ppl"]["ur"]), "base_en": f(models["base"]["test_ppl"]["en"]),
        "ours_ur": f(models["cpt-sft"]["test_ppl"]["ur"]), "ours_en": f(models["cpt-sft"]["test_ppl"]["en"]),
        "direct_ur": f(models["sft-direct"]["test_ppl"]["ur"]), "direct_en": f(models["sft-direct"]["test_ppl"]["en"]),
        "cpt_ur": f(models["cpt-u75"]["test_ppl"]["ur"]), "cpt_en": f(models["cpt-u75"]["test_ppl"]["en"]),
        "ours_en_change": pct(models["cpt-sft"]["test_ppl_change"]["en"], 0, True),
        "direct_en_change": pct(models["sft-direct"]["test_ppl_change"]["en"], 0, True),
        "ours_vs_direct_ur": pct(-comp["test_ppl_change"]["ur"], 0),
        "judge_model": esc(q2["control"]["judge"]["model"].split("@")[0]),
        "ours_all": f(pw["cpt-sft"]["all"]["overall"]), "direct_all": f(pw["sft-direct"]["all"]["overall"]),
        "instruct_all": f(pw["instruct"]["all"]["overall"]), "base_all": f(pw["base"]["all"]["overall"]),
        "ours_judge_ur": f(pw["cpt-sft"]["ur"]["overall"]), "instruct_judge_ur": f(pw["instruct"]["ur"]["overall"]),
        "base_judge_ur": f(pw["base"]["ur"]["overall"]), "direct_judge_ur": f(pw["sft-direct"]["ur"]["overall"]),
        "ours_judge_en": f(pw["cpt-sft"]["en"]["overall"]), "instruct_judge_en": f(pw["instruct"]["en"]["overall"]),
        "ours_acc_ur": f(pw["cpt-sft"]["ur"]["accuracy"]), "ours_flu_ur": f(pw["cpt-sft"]["ur"]["fluency"]),
        "ours_ins_ur": f(pw["cpt-sft"]["ur"]["instructions"]), "instruct_acc_ur": f(pw["instruct"]["ur"]["accuracy"]),
        "instruct_flu_ur": f(pw["instruct"]["ur"]["fluency"]),
        "acc_ur_max": f(max(pw[m]["ur"]["accuracy"] for m in CHAT_MODELS)),
        "ours_lang_ur": pct(models["cpt-sft"]["in_language_rate"]["ur"]),
        "instruct_lang_ur": pct(models["instruct"]["in_language_rate"]["ur"]),
        "base_lang_ur": pct(models["base"]["in_language_rate"]["ur"]),
        "instruct_en_on_ur": str(am["models"]["instruct"]["language"]["ur"]["buckets"]["en"]),
        "instruct_en_on_tr_ur": instruct_en_on_tr_ur(am),
        "base_gurmukhi": str(scripts["base"]["gurmukhi"]),
        "ours_limit": str(models["cpt-sft"]["hit_token_limit"]["all"]),
        "instruct_limit": str(models["instruct"]["hit_token_limit"]["all"]),
        "base_limit": str(models["base"]["hit_token_limit"]["all"]),
        "d_all": f"{paired['all']['mean_difference']:+.2f}",
        "d_all_ci": f"[{paired['all']['ci95'][0]:+.2f}, {paired['all']['ci95'][1]:+.2f}]",
        "d_ur": f"{paired['ur']['mean_difference']:+.2f}",
        "d_ur_ci": f"[{paired['ur']['ci95'][0]:+.2f}, {paired['ur']['ci95'][1]:+.2f}]",
        "d_ur_p": f"{paired['ur']['sign_test_p']:.3f}",
        "d_en": f"{paired['en']['mean_difference']:+.2f}",
        "d_en_ci": f"[{paired['en']['ci95'][0]:+.2f}, {paired['en']['ci95'][1]:+.2f}]",
        "d_sum_ur": f"{paired['summarization/ur']['mean_difference']:+.2f}",
        "pw_wins": str(comp["judge_pairwise"]["all"]["wins"]), "pw_ties": str(comp["judge_pairwise"]["all"]["ties"]),
        "pw_losses": str(comp["judge_pairwise"]["all"]["losses"]),
        "pw_agree": pct(comp["judge_pairwise"]["all"]["order_agreement_rate"]),
        "pw_sum_agree": pct(comp["judge_pairwise"]["summarization"]["order_agreement_rate"]),
        "chrf_sum_ur_ours": f(models["cpt-sft"]["chrf++"]["summarization/ur"], 1),
        "chrf_sum_ur_direct": f(models["sft-direct"]["chrf++"]["summarization/ur"], 1),
        "chrf_tr_ur_ours": f(models["cpt-sft"]["chrf++"]["translation/ur"], 1),
        "chrf_tr_ur_direct": f(models["sft-direct"]["chrf++"]["translation/ur"], 1),
        "chrf_tr_ur_instruct": f(models["instruct"]["chrf++"]["translation/ur"], 1),
        "hall_ours": pct(models["cpt-sft"]["hallucination"]["without_translation"]),
        "hall_direct": pct(models["sft-direct"]["hallucination"]["without_translation"]),
        "hall_instruct": pct(models["instruct"]["hallucination"]["without_translation"]),
        "hall_base": pct(models["base"]["hallucination"]["without_translation"]),
        "val_ur_ours": f(q2["sft"]["cpt-sft"]["final_val_loss"]["ur"], 3),
        "val_ur_direct": f(q2["sft"]["sft-direct"]["final_val_loss"]["ur"], 3),
        "val_en_ours": f(q2["sft"]["cpt-sft"]["final_val_loss"]["en"], 3),
        "val_en_direct": f(q2["sft"]["sft-direct"]["final_val_loss"]["en"], 3),
        "ours_tr_ur": f(pw["cpt-sft"]["translation/ur"]["overall"]),
        "ours_tr_en": f(pw["cpt-sft"]["translation/en"]["overall"]),
        "t_cpt_data": t_cpt_data(r), "t_sft_sources": t_sft_sources(r), "t_hparams": t_hparams(r), "t_q1": t_q1(r),
        "t_main": t_main(r), "t_criteria": t_criteria(r), "t_q2": t_q2(r),
        **{f"ex_{k}": example_block(r, k) for k in EXAMPLES},
    }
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
