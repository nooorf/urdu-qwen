"""Step 10: the human check of the judge. A person who reads Urdu and English rates a blind sample of the replies
the judge scored, with the judge's own rubric, and the agreement goes in the report.

    python eval/human_check.py sample           # -> results/human_check/sample.jsonl (the key) and form.html
    open results/human_check/form.html          # rate in the browser; "Download ratings" saves ratings.json
    mv ~/Downloads/ratings.json results/human_check/
    python eval/human_check.py score            # -> results/judge_agreement.json

sample: from the pointwise judgments with a verdict (eval/judge.py load_judgments), --per-cell per model x task x
language (4 x 3 x 2 cells; 2 each = 48), drawn with a fixed seed and shown in a shuffled order. The form is blind:
it shows the task, the reference and the reply, as the judge saw them, but neither the model nor the judge's
scores. Those are in sample.jsonl, the key, which the rater should not open before rating. The form saves its
progress in the browser and downloads the ratings as JSON; "Load ratings" continues from a downloaded file.

score: the rater's scores against the judge's, overall and per language, task and model: mean of each, the judge's
mean minus the human's (above 0: the judge is more lenient), mean absolute difference, exact and within-1
agreement, quadratic-weighted Cohen's kappa and Spearman's rho; for the hallucination flag, agreement, Cohen's
kappa and the 2 x 2 table, with and without translation. Ratings must be for this sample (its sha256); items not
yet rated are left out and counted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import judge  # noqa: E402

log = logging.getLogger("human_check")

MODELS = ("base", "instruct", "cpt-sft", "sft-direct")
TASKS = tuple(judge.TASK)
LANGS = tuple(judge.LANGUAGE)
SCORES = (*judge.CRITERIA, "overall")
DIR = ROOT / "results" / "human_check"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample", help="draw the blind sample and write the rating form")
    s.add_argument("--judge-dir", type=Path, default=ROOT / "results" / "judge")
    s.add_argument("--generations", type=Path, default=ROOT / "results" / "generations")
    s.add_argument("--prompts", type=Path, default=ROOT / "eval" / "prompts.jsonl")
    s.add_argument("--models", nargs="+", default=list(MODELS))
    s.add_argument("--per-cell", type=int, default=2, help="judgments per model x task x language")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out-dir", type=Path, default=DIR)
    s.add_argument("--force", action="store_true", help="replace an existing sample (and invalidate its ratings)")
    c = sub.add_parser("score", help="compare the ratings with the judge")
    c.add_argument("--sample", type=Path, default=DIR / "sample.jsonl")
    c.add_argument("--ratings", type=Path, default=DIR / "ratings.json")
    c.add_argument("--out", type=Path, default=ROOT / "results" / "judge_agreement.json")
    return p.parse_args(argv)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- sample

def draw(point: list[dict[str, Any]], models: Sequence[str], per_cell: int, seed: int) -> list[dict[str, Any]]:
    """per_cell judgments with a verdict from each model x task x language, in a shuffled order."""
    rng = random.Random(seed)
    picked: list[dict[str, Any]] = []
    for model in models:
        for task in TASKS:
            for lang in LANGS:
                pool = sorted((r for r in point if r["models"][0] == model and r["task"] == task
                               and r["lang"] == lang and r["parsed"] is not None), key=lambda r: r["id"])
                if len(pool) < per_cell:
                    raise SystemExit(f"{model} {task}/{lang}: {len(pool)} judgments with a verdict, need {per_cell}")
                picked.extend(rng.sample(pool, per_cell))
    rng.shuffle(picked)
    return picked


def cmd_sample(args: argparse.Namespace) -> list[dict[str, Any]]:
    key_path, form_path = args.out_dir / "sample.jsonl", args.out_dir / "form.html"
    if key_path.exists() and not args.force:
        raise SystemExit(f"{key_path} exists; ratings may refer to it. --force replaces it")
    point, _, judge_id, version = judge.load_judgments(args.judge_dir)
    prompts = {p["id"]: p for p in judge.read_jsonl(args.prompts)}
    replies = {m: {g["id"]: g["output"] for g in judge.read_jsonl(args.generations / f"{m}.jsonl")}
               for m in args.models}
    key = []
    for n, r in enumerate(draw(point, args.models, args.per_cell, args.seed), start=1):
        model = r["models"][0]
        key.append({"n": n, "id": r["id"], "model": model, "task": r["task"], "lang": r["lang"],
                    "judge": judge_id, "prompt_version": version, "judge_scores": r["parsed"],
                    "judge_raw": r["raw"], "reply_sha256": hashlib.sha256(
                        replies[model][r["id"]].encode("utf-8")).hexdigest()})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    key_path.write_text("".join(json.dumps(k, ensure_ascii=False) + "\n" for k in key), encoding="utf-8")
    items = [{"n": k["n"], "task": k["task"], "lang": k["lang"], "prompt": prompts[k["id"]]["prompt"],
              "reference": prompts[k["id"]]["reference"], "answer": replies[k["model"]][k["id"]]} for k in key]
    form_path.write_text(form_html(items, sha256_file(key_path)), encoding="ascii")
    log.info("%d judgments sampled -> %s (the key: do not open before rating) and %s", len(key), key_path, form_path)
    return key


def rubric() -> dict[str, Any]:
    """The judge's rubric, per task and language, as the form shows it."""
    out: dict[str, Any] = {}
    for task in TASKS:
        for lang in LANGS:
            t = judge.criteria_text(task, lang)
            out[f"{task}/{lang}"] = {"task": t["task"], "language": t["language"], "accuracy": t["accuracy"],
                                     "fluency": t["fluency"], "instructions": t["instructions"],
                                     "hallucination": t["hallucination"]}
    return out


def form_html(items: list[dict[str, Any]], sample_sha: str) -> str:
    data = json.dumps({"sample_sha256": sample_sha, "items": items, "rubric": rubric()}, ensure_ascii=True)
    return FORM.replace("__DATA__", data.replace("</", "<\\/"))


FORM = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Judge check: rate the replies</title>
<style>
  :root { --ink: #1d1d1f; --muted: #6e6e73; --line: #d9d9de; --bg: #f6f6f3; --card: #fff; --accent: #0b6e4f;
          --warn: #b3261e; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 15px/1.55 -apple-system, "Segoe UI", system-ui, sans-serif; color: var(--ink);
         background: var(--bg); }
  header { position: sticky; top: 0; z-index: 2; background: var(--bg); border-bottom: 1px solid var(--line);
           padding: 10px 24px; }
  .bar { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; max-width: 980px; margin: 0 auto; }
  .bar h1 { font-size: 16px; margin: 0 auto 0 0; }
  .progress { font-variant-numeric: tabular-nums; color: var(--muted); }
  button, label.file { font: inherit; border: 1px solid var(--line); background: var(--card); border-radius: 6px;
                       padding: 5px 12px; cursor: pointer; }
  button.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
  .dots { max-width: 980px; margin: 8px auto 0; display: flex; flex-wrap: wrap; gap: 4px; }
  .dots a { width: 26px; height: 22px; font-size: 11px; display: grid; place-items: center; border-radius: 4px;
            text-decoration: none; color: var(--muted); border: 1px solid var(--line); background: var(--card); }
  .dots a.done { background: var(--accent); color: #fff; border-color: var(--accent); }
  main { max-width: 980px; margin: 0 auto; padding: 16px 24px 80px; }
  .intro { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 12px 18px; }
  .intro li { margin: 4px 0; }
  article { background: var(--card); border: 1px solid var(--line); border-radius: 8px; margin: 18px 0;
            padding: 14px 18px; scroll-margin-top: 110px; }
  article.done { border-left: 4px solid var(--accent); }
  .head { display: flex; gap: 10px; align-items: baseline; }
  .head h2 { font-size: 15px; margin: 0; }
  .tag { color: var(--muted); font-size: 13px; }
  .box { border: 1px solid var(--line); border-radius: 6px; padding: 8px 12px; margin: 8px 0;
         white-space: pre-wrap; overflow-wrap: anywhere; unicode-bidi: plaintext; text-align: start; max-height: 340px; overflow: auto; }
  .box.answer { border-color: #9cc9b7; background: #f4faf7; max-height: 480px; }
  .label { font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); margin-top: 10px; }
  /* Latin from a Latin font; Urdu falls through to a Nastaliq font, which needs taller lines */
  .box { font-family: "Helvetica Neue", "Noto Nastaliq Urdu", "Jameel Noori Nastaleeq", "Geeza Pro",
                      sans-serif; }
  .box.ur { line-height: 2.2; font-size: 16.5px; }
  details { margin: 8px 0; font-size: 13.5px; color: #333; }
  details summary { cursor: pointer; color: var(--muted); }
  details dl { margin: 6px 0 0; } details dt { font-weight: 600; } details dd { margin: 0 0 6px 0; }
  .scores { display: grid; grid-template-columns: 130px 1fr; gap: 6px 12px; align-items: center; margin-top: 10px; }
  .opts { display: flex; gap: 6px; flex-wrap: wrap; }
  .opts label { border: 1px solid var(--line); border-radius: 6px; padding: 3px 11px; cursor: pointer;
                user-select: none; font-variant-numeric: tabular-nums; }
  .opts input { position: absolute; opacity: 0; pointer-events: none; }
  .opts input:checked + span { font-weight: 700; }
  .opts label:has(input:checked) { background: var(--accent); color: #fff; border-color: var(--accent); }
  .opts label:has(input:focus-visible) { outline: 2px solid var(--accent); outline-offset: 2px; }
  textarea { width: 100%; font: inherit; border: 1px solid var(--line); border-radius: 6px; padding: 6px; }
  .missing { color: var(--warn); font-size: 13px; }
</style>
</head>
<body>
<header>
  <div class="bar">
    <h1>Judge check</h1>
    <span class="progress" id="progress"></span>
    <label class="file">Load ratings<input type="file" id="load" accept="application/json" hidden></label>
    <button class="primary" id="download">Download ratings</button>
  </div>
  <nav class="dots" id="dots" aria-label="Items"></nav>
</header>
<main>
  <section class="intro">
    <p><strong>Rate each reply as the judge was asked to.</strong> The model and the judge's scores are hidden.</p>
    <ul>
      <li>Each criterion is scored from 1 to 5: 1 = fails completely, 2 = poor, 3 = partly acceptable,
          4 = good with minor problems, 5 = fully meets the criterion. Open "Rubric" on an item for its wording.</li>
      <li>A reply that is not in the required language, or only partly, gets at most 2 for Fluency and at most 2
          for Instructions.</li>
      <li>Hallucination: yes or no, as the rubric asks for the task.</li>
      <li>Your ratings are saved in this browser as you go. When you finish (or to stop for now), press
          <em>Download ratings</em> and put <code>ratings.json</code> in <code>results/human_check/</code>.</li>
    </ul>
  </section>
  <div id="items"></div>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
(function () {
  const DATA = JSON.parse(document.getElementById("data").textContent);
  const STORE = "judge-check-" + DATA.sample_sha256;
  const FIELDS = [["accuracy", "Accuracy", [1, 2, 3, 4, 5]], ["fluency", "Fluency", [1, 2, 3, 4, 5]],
                  ["instructions", "Instructions", [1, 2, 3, 4, 5]], ["hallucination", "Hallucination", ["no", "yes"]]];
  const TASK_NAME = {qa: "Question answering", summarization: "Summarization", translation: "Translation"};
  const URDU = new RegExp("[" + String.fromCharCode(0x600) + "-" + String.fromCharCode(0x6ff) + "]");
  let ratings = {};
  try { ratings = JSON.parse(localStorage.getItem(STORE) || "{}"); } catch (e) { ratings = {}; }

  const el = (tag, attrs, text) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const complete = r => Boolean(r) && FIELDS.every(([f]) => r[f] !== undefined && r[f] !== null);

  function box(label, text, cls) {
    const wrap = el("div");
    wrap.append(el("div", {class: "label"}, label));
    const urdu = URDU.test(text) ? " ur" : "";
    wrap.append(el("div", {class: "box " + (cls || "") + urdu}, text));   // direction per paragraph (CSS)
    return wrap;
  }

  function render() {
    const root = document.getElementById("items"), dots = document.getElementById("dots");
    for (const item of DATA.items) {
      const n = String(item.n), r = DATA.rubric[item.task + "/" + item.lang];
      const art = el("article", {id: "item-" + n});
      const head = el("div", {class: "head"});
      head.append(el("h2", {}, "Item " + n + " of " + DATA.items.length));
      head.append(el("span", {class: "tag"}, TASK_NAME[item.task] + " " + String.fromCharCode(183) + " the reply must be in " + r.language));
      art.append(head);
      const det = el("details");
      det.append(el("summary", {}, "Rubric"));
      const dl = el("dl");
      for (const [k, name] of [["accuracy", "Accuracy"], ["fluency", "Fluency"], ["instructions", "Instructions"],
                               ["hallucination", "Hallucination"]]) {
        dl.append(el("dt", {}, name)); dl.append(el("dd", {}, r[k]));
      }
      det.append(dl);
      art.append(det);
      art.append(box("Task given to the model", item.prompt));
      art.append(box("Reference answer", item.reference));
      art.append(box("Reply to rate", item.answer, "answer"));
      const grid = el("div", {class: "scores"});
      for (const [field, name, values] of FIELDS) {
        grid.append(el("span", {id: "lab-" + n + "-" + field}, name));
        const opts = el("div", {class: "opts", role: "radiogroup", "aria-labelledby": "lab-" + n + "-" + field});
        for (const v of values) {
          const lab = el("label"), inp = el("input", {type: "radio", name: n + "-" + field, value: String(v)});
          const cur = (ratings[n] || {})[field];
          if (cur !== undefined && String(cur === true ? "yes" : cur === false ? "no" : cur) === String(v)) inp.checked = true;
          inp.addEventListener("change", () => {
            ratings[n] = ratings[n] || {};
            ratings[n][field] = field === "hallucination" ? v === "yes" : v;
            save();
          });
          lab.append(inp, el("span", {}, String(v)));
          opts.append(lab);
        }
        grid.append(opts);
      }
      grid.append(el("span", {}, "Note (optional)"));
      const note = el("textarea", {rows: "1", "aria-label": "Note for item " + n});
      note.value = (ratings[n] || {}).note || "";
      note.addEventListener("input", () => { ratings[n] = ratings[n] || {}; ratings[n].note = note.value; save(); });
      grid.append(note);
      art.append(grid);
      root.append(art);
      const dot = el("a", {href: "#item-" + n, id: "dot-" + n, "aria-label": "Item " + n}, n);
      dots.append(dot);
    }
    status();
  }

  function status() {
    let done = 0;
    for (const item of DATA.items) {
      const n = String(item.n), ok = complete(ratings[n]);
      done += ok;
      document.getElementById("item-" + n).classList.toggle("done", ok);
      document.getElementById("dot-" + n).classList.toggle("done", ok);
    }
    document.getElementById("progress").textContent = done + " of " + DATA.items.length + " rated";
  }

  function save() { localStorage.setItem(STORE, JSON.stringify(ratings)); status(); }

  document.getElementById("download").addEventListener("click", () => {
    const out = {sample_sha256: DATA.sample_sha256, saved: new Date().toISOString(), ratings: ratings};
    const blob = new Blob([JSON.stringify(out, null, 1)], {type: "application/json"});
    const a = el("a", {href: URL.createObjectURL(blob), download: "ratings.json"});
    document.body.append(a); a.click(); a.remove();
  });

  document.getElementById("load").addEventListener("change", async ev => {
    const file = ev.target.files[0];
    if (!file) return;
    const got = JSON.parse(await file.text());
    if (got.sample_sha256 !== DATA.sample_sha256) { alert("These ratings are for a different sample."); return; }
    ratings = got.ratings || {};
    localStorage.setItem(STORE, JSON.stringify(ratings));
    location.reload();
  });

  render();
})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------- score

def ranks(xs: Sequence[float]) -> list[float]:
    """Ranks from 1, ties sharing their mean rank."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 2:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx, syy = sum((x - mx) ** 2 for x in xs), sum((y - my) ** 2 for y in ys)
    return round(sxy / (sxx * syy) ** 0.5, 4) if sxx and syy else None


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    return pearson(ranks(xs), ranks(ys))


def weighted_kappa(a: Sequence[int], b: Sequence[int], categories: Sequence[int] = (1, 2, 3, 4, 5)) -> float | None:
    """Cohen's kappa with quadratic weights, for two raters' scores on the same items."""
    n, k = len(a), len(categories)
    if n == 0:
        return None
    idx = {c: i for i, c in enumerate(categories)}
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1 / n
    pa = [sum(row) for row in obs]
    pb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    w = [[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)]
    observed = sum(w[i][j] * obs[i][j] for i in range(k) for j in range(k))
    expected = sum(w[i][j] * pa[i] * pb[j] for i in range(k) for j in range(k))
    return round(1 - observed / expected, 4) if expected else None


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def score_agreement(judge_s: list[float], human_s: list[float], integer: bool) -> dict[str, Any]:
    diffs = [j - h for j, h in zip(judge_s, human_s)]
    out: dict[str, Any] = {
        "n": len(diffs), "judge_mean": round(statistics.fmean(judge_s), 4),
        "human_mean": round(statistics.fmean(human_s), 4), "judge_minus_human": round(statistics.fmean(diffs), 4),
        "mean_abs_difference": round(statistics.fmean(abs(d) for d in diffs), 4),
        "within_1": round(sum(abs(d) <= 1 for d in diffs) / len(diffs), 4), "spearman": spearman(judge_s, human_s)}
    if integer:
        out["exact"] = round(sum(d == 0 for d in diffs) / len(diffs), 4)
        out["weighted_kappa"] = weighted_kappa([int(x) for x in judge_s], [int(x) for x in human_s])
    return out


def flag_agreement(judge_f: list[bool], human_f: list[bool]) -> dict[str, Any]:
    n = len(judge_f)
    table = {f"judge_{'yes' if j else 'no'}_human_{'yes' if h else 'no'}": 0
             for j in (True, False) for h in (True, False)}
    for j, h in zip(judge_f, human_f):
        table[f"judge_{'yes' if j else 'no'}_human_{'yes' if h else 'no'}"] += 1
    return {"n": n, "judge_yes_rate": round(sum(judge_f) / n, 4), "human_yes_rate": round(sum(human_f) / n, 4),
            "agreement": round(sum(j == h for j, h in zip(judge_f, human_f)) / n, 4),
            "kappa": cohen_kappa(judge_f, human_f), "table": table}


def agreement(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    out: dict[str, Any] = {"n": len(rows)}
    for name in SCORES:
        out[name] = score_agreement([r["judge"][name] for r in rows], [r["human"][name] for r in rows],
                                    integer=name != "overall")
    out["hallucination"] = flag_agreement([r["judge"]["hallucination"] for r in rows],
                                          [r["human"]["hallucination"] for r in rows])
    return out


def human_scores(rating: dict[str, Any]) -> dict[str, Any] | None:
    """The rating in the judge's form (with overall), or None if a field is missing or out of range."""
    out: dict[str, Any] = {}
    for name in judge.CRITERIA:
        value = rating.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 5:
            return None
        out[name] = value
    if not isinstance(rating.get("hallucination"), bool):
        return None
    out["hallucination"] = rating["hallucination"]
    out["overall"] = round(sum(out[c] for c in judge.CRITERIA) / len(judge.CRITERIA), 4)
    return out


def cmd_score(args: argparse.Namespace) -> dict[str, Any]:
    from train.runinfo import write_json
    key = judge.read_jsonl(args.sample)
    got = json.loads(args.ratings.read_text(encoding="utf-8"))
    sample_sha = sha256_file(args.sample)
    if got.get("sample_sha256") != sample_sha:
        raise SystemExit(f"{args.ratings} rates a different sample than {args.sample}")
    rows, unrated, notes = [], [], {}
    for k in key:
        rating = got["ratings"].get(str(k["n"]), {})
        human = human_scores(rating)
        if human is None:
            unrated.append(k["n"])
            continue
        if rating.get("note"):
            notes[str(k["n"])] = rating["note"]
        rows.append({**k, "judge": k["judge_scores"], "human": human})
    if not rows:
        raise SystemExit("no complete ratings yet")
    if unrated:
        log.warning("%d of %d items not (fully) rated, left out: %s", len(unrated), len(key), unrated)
    cells: dict[str, Any] = {"all": agreement(rows)}
    for lang in LANGS:
        cells[lang] = agreement([r for r in rows if r["lang"] == lang])
    for task in TASKS:
        cells[task] = agreement([r for r in rows if r["task"] == task])
    cells["without_translation"] = agreement([r for r in rows if r["task"] != "translation"])
    per_model = {m: {"n": len(rs), "judge_overall": round(statistics.fmean(r["judge"]["overall"] for r in rs), 4),
                     "human_overall": round(statistics.fmean(r["human"]["overall"] for r in rs), 4)}
                 for m in sorted({r["model"] for r in rows}) for rs in [[r for r in rows if r["model"] == m]]}
    result = {
        "what": "a person's blind ratings of a sample of replies against the judge's, same rubric (eval/judge.py)",
        "judge": key[0]["judge"], "prompt_version": key[0]["prompt_version"], "sample_sha256": sample_sha,
        "rated": len(rows), "sample_size": len(key), "unrated": unrated, "cells": cells, "per_model": per_model,
        "items": [{"n": r["n"], "id": r["id"], "model": r["model"], "judge": r["judge"], "human": r["human"]}
                  for r in rows],
        "notes": notes,
    }
    write_json(args.out, result)
    for cell in ("all", "ur", "en"):
        c = cells[cell]
        if c["n"]:
            o, h = c["overall"], c["hallucination"]
            log.info("%s (n %d): overall judge %.2f vs human %.2f, |diff| %.2f, rho %s; accuracy kappa %s; "
                     "hallucination agreement %.2f, kappa %s", cell, c["n"], o["judge_mean"], o["human_mean"],
                     o["mean_abs_difference"], o["spearman"], c["accuracy"]["weighted_kappa"], h["agreement"],
                     h["kappa"])
    return result


def main(argv: list[str] | None = None) -> Any:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return cmd_sample(args) if args.command == "sample" else cmd_score(args)


if __name__ == "__main__":
    main()
