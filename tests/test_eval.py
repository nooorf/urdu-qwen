"""Tests for eval/models.py, perplexity.py, generate.py, auto_metrics.py and judge.py. Models are a tiny random
Qwen2 with the real Qwen2.5 tokenizer (local Hugging Face cache); the judge's logic is tested with a fake judge."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from eval import auto_metrics, generate, judge, perplexity  # noqa: E402
from eval.models import HUB, ModelSpec, resolve  # noqa: E402
from train.cpt import BASE_MODEL, BASE_REVISION  # noqa: E402
from train.data import DTYPE  # noqa: E402

UR = "".join(chr(c) for c in (0x06A9, 0x062A, 0x0627, 0x0628, 0x0020, 0x0627, 0x0686, 0x06BE, 0x06CC, 0x06C1, 0x06D2))
UR2 = "".join(chr(c) for c in (0x0634, 0x06C1, 0x0631, 0x0020, 0x0628, 0x0691, 0x0627, 0x06C1, 0x06D2))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> Path:
    try:
        tok = transformers.AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=True)
    except OSError:
        pytest.skip("Qwen/Qwen2.5-0.5B tokenizer not in the local Hugging Face cache")
    path = tmp_path_factory.mktemp("tiny")
    config = transformers.Qwen2Config(vocab_size=151_936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                                      tie_word_embeddings=True)
    torch.manual_seed(0)
    transformers.Qwen2ForCausalLM(config).save_pretrained(path)
    tok.save_pretrained(path)
    return path


def prompt_rows() -> list[dict]:
    rows = []
    for task in ("qa", "summarization", "translation"):
        for lang, ref in (("ur", UR), ("en", "Islamabad is the capital.")):
            for k in range(2):
                rows.append({"id": f"{task}-{lang}-{k}", "task": task, "lang": lang, "instruction": "",
                             "input": f"input {k}", "prompt": f"{task} prompt {k} in {lang}", "reference": ref})
    return rows


@pytest.fixture()
def prompts_file(tmp_path: Path) -> Path:
    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in prompt_rows()), encoding="utf-8")
    return path


# ------------------------------------------------------------------ models

def test_resolve(tmp_path: Path) -> None:
    assert resolve("base", tmp_path) == ModelSpec("base", BASE_MODEL, BASE_REVISION)
    assert resolve("instruct", tmp_path).revision == HUB["instruct"][1]
    (tmp_path / "cpt-sft" / "merged").mkdir(parents=True)
    assert resolve("cpt-sft", tmp_path).path == str(tmp_path / "cpt-sft" / "merged")
    with pytest.raises(SystemExit, match="not found"):
        resolve("sft-direct", tmp_path)
    assert resolve("x=/a/b@rev1", tmp_path) == ModelSpec("x", "/a/b", "rev1")
    assert resolve("x=org/model", tmp_path) == ModelSpec("x", "org/model", None)


# ------------------------------------------------------------------ perplexity

def test_perplexity_matches_a_direct_computation(tiny: Path, tmp_path: Path) -> None:
    data = tmp_path / "cpt"
    (data / "heldout").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for lang in ("ur", "en"):
        rng.integers(0, 150_000, 100).astype(DTYPE).tofile(data / "heldout" / f"test_{lang}.bin")
    out = tmp_path / "ppl"
    res = perplexity.main(["--models", f"tiny={tiny}", "--data-dir", str(data), "--seq-len", "16",
                           "--batch-size", "4", "--out-dir", str(out), "--cpu"])
    ur = res["tiny"]["languages"]["ur"]
    assert ur["blocks"] == 6 and ur["tokens_scored"] == 6 * 15             # 100 tokens: 6 blocks, 4 left over
    # Direct: the whole first 96 tokens as 6 separate blocks, summed cross-entropy.
    model = transformers.AutoModelForCausalLM.from_pretrained(tiny).eval()
    ids = torch.from_numpy(np.fromfile(data / "heldout" / "test_ur.bin", dtype=DTYPE)[:96].astype(np.int64)).view(6, 16)
    with torch.no_grad():
        logits = model(input_ids=ids).logits
    nll = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
    assert ur["loss"] == pytest.approx(float(nll), rel=1e-5) and ur["ppl"] == pytest.approx(math.exp(float(nll)), rel=1e-5)
    saved = json.loads((out / "tiny.json").read_text())
    assert saved["languages"]["en"]["tokens_scored"] == 90 and saved["model"]["dtype"] == "float32"
    assert perplexity.main(["--models", f"tiny={tiny}", "--data-dir", str(data), "--out-dir", str(out),
                            "--seq-len", "16", "--cpu"]) == {}                # results exist: skipped


# ------------------------------------------------------------------ generate

def test_stop_ids_and_system_prompt(tiny: Path) -> None:
    from train.sft import default_system_prompt
    tok = transformers.AutoTokenizer.from_pretrained(tiny)
    assert generate.stop_ids(tok) == [151_645, 151_643]
    assert default_system_prompt(tok) == "You are a helpful assistant."


def test_generate_writes_every_prompt_in_order(tiny: Path, prompts_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "gen"
    res = generate.main(["--models", f"m={tiny}", "--prompts", str(prompts_file), "--out-dir", str(out),
                         "--max-new-tokens", "5", "--cpu"])
    rows = [json.loads(x) for x in (out / "m.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == [p["id"] for p in prompt_rows()]
    assert all(r["new_tokens"] <= 5 and r["finish"] in ("stop", "length") for r in rows)
    meta = json.loads((out / "m.meta.json").read_text())
    assert meta["decoding"] == {"do_sample": False, "repetition_penalty": 1.1, "max_new_tokens": 5}
    assert meta["system_prompt"] == "You are a helpful assistant." and meta["prompts"]["n"] == 12
    assert meta["finish"]["stop"] + meta["finish"]["length"] == 12 and len(res["m"]) == 12
    again = generate.main(["--models", f"m={tiny}", "--prompts", str(prompts_file), "--out-dir", str(out), "--cpu"])
    assert again == {}                                                        # exists: skipped


def test_generate_one_is_deterministic(tiny: Path) -> None:
    model = transformers.AutoModelForCausalLM.from_pretrained(tiny).eval()
    tok = transformers.AutoTokenizer.from_pretrained(tiny)
    dec = {**generate.DECODING, "max_new_tokens": 6}
    a = generate.generate_one(model, tok, "hello", dec, generate.stop_ids(tok), "cpu")
    b = generate.generate_one(model, tok, "hello", dec, generate.stop_ids(tok), "cpu")
    assert a == b and a["new_tokens"] <= 6


# ------------------------------------------------------------------ auto metrics

def test_buckets_and_language() -> None:
    assert auto_metrics.bucket(None) == "none" and auto_metrics.bucket(1.0) == "ur"
    assert auto_metrics.bucket(0.8) == "ur" and auto_metrics.bucket(0.6) == "mostly_ur"
    assert auto_metrics.bucket(0.3) == "mixed" and auto_metrics.bucket(0.1) == "en"
    assert auto_metrics.in_language(UR + " Nyssi", "ur") and not auto_metrics.in_language("Hello there", "ur")
    assert auto_metrics.in_language("Hello there", "en") and not auto_metrics.in_language(UR, "en")
    assert not auto_metrics.in_language("123", "en")                         # no letters: not in any language


def test_auto_metrics(tmp_path: Path, prompts_file: Path) -> None:
    gen = tmp_path / "gen"
    gen.mkdir()
    rows = []
    for p in prompt_rows():
        # Perfect replies, except English QA answered in Urdu and one empty Urdu summary.
        output = p["reference"]
        if p["task"] == "qa" and p["lang"] == "en":
            output = UR2
        if p["id"] == "summarization-ur-1":
            output = ""
        rows.append({"id": p["id"], "task": p["task"], "lang": p["lang"], "output": output,
                     "finish": "length" if p["id"] == "qa-en-0" else "stop", "new_tokens": 3})
    (gen / "m.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    res = auto_metrics.main(["--generations", str(gen), "--prompts", str(prompts_file), "--out", str(tmp_path / "a.json")])
    m = res["models"]["m"]
    assert m["language"]["all"]["in_language"] == 9                           # 12 - 2 (English QA) - 1 (empty)
    assert m["language"]["qa/en"]["buckets"]["ur"] == 2 and m["language"]["all"]["buckets"]["none"] == 1
    assert m["finish"]["all"] == {"length": 1, "empty": 1, "n": 12}
    assert m["chrf"]["translation/ur"]["chrf++"] == 100.0 and m["chrf"]["translation/en"]["chrf++"] == 100.0
    assert m["chrf"]["summarization/ur"]["chrf++"] < 100.0
    assert "qa/ur" not in m["chrf"]
    assert res["reference"]["all"]["in_language_rate"] == 1.0
    bad = gen / "stale.jsonl"
    bad.write_text(json.dumps({"id": "nope", "task": "qa", "lang": "en", "output": "x", "finish": "stop"}) + "\n")
    with pytest.raises(SystemExit, match="unknown prompt ids"):
        auto_metrics.main(["--generations", str(gen), "--prompts", str(prompts_file), "--out", str(tmp_path / "b.json")])


# ------------------------------------------------------------------ judge: prompts and parsing

def test_parse_pointwise() -> None:
    raw = "Rationale: fine.\nAccuracy: 4\nFluency: 5\nInstructions: 3\nHallucination: no"
    assert judge.parse_pointwise(raw) == {"accuracy": 4, "fluency": 5, "instructions": 3, "hallucination": False,
                                          "overall": 4.0}
    bold = "**Accuracy:** 2\n**Fluency**: 2\n- Instructions: 1\nHallucination: Yes\nAccuracy: 3"
    assert judge.parse_pointwise(bold) == {"accuracy": 3, "fluency": 2, "instructions": 1, "hallucination": True,
                                           "overall": 2.0}                # the last Accuracy line wins
    assert judge.parse_pointwise("Accuracy: 4\nFluency: 5\nInstructions: 3") is None          # no flag
    assert judge.parse_pointwise("Accuracy: 7\nFluency: 5\nInstructions: 3\nHallucination: no") is None


def test_parse_pairwise() -> None:
    assert judge.parse_pairwise("Rationale: x\nWinner: A") == "A"
    assert judge.parse_pairwise("Winner: **b**") == "B"
    assert judge.parse_pairwise("Winner: Tie") == "tie"
    assert judge.parse_pairwise("A is better") is None
    assert judge.parse_pairwise("Rationale: x\n\nWinner: Answer B") == "B"
    assert judge.parse_pairwise("Winner: **Answer A**") == "A"
    assert judge.parse_pairwise("Winner: Answers differ") is None


def test_prompts_carry_the_task_reference_answer_and_language() -> None:
    item = {"id": "s", "task": "summarization", "lang": "ur", "prompt": "ARTICLE TEXT", "reference": "REF"}
    text = judge.pointwise_prompt(item, "THE ANSWER")
    for part in ("ARTICLE TEXT", "REF", "THE ANSWER", "must be in Urdu", "faithful to the article",
                 "Hallucination: <yes or no>"):
        assert part in text
    pair = judge.pairwise_prompt({**item, "task": "translation", "lang": "en"}, "FIRST", "SECOND")
    assert "[Answer A]\nFIRST\n" in pair and "[Answer B]\nSECOND\n" in pair and "must be in English" in pair
    assert "Winner: <A, B or tie>" in pair


# ------------------------------------------------------------------ judge: runs and summaries

def write_gens(gen: Path, name: str, outputs: dict[str, str]) -> None:
    gen.mkdir(exist_ok=True)
    rows = [{"id": p["id"], "task": p["task"], "lang": p["lang"], "output": outputs.get(p["id"], f"{name} answer"),
             "finish": "stop"} for p in prompt_rows()]
    (gen / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class FakeJudge:
    """Scores 5 for answers containing 'good', 2 otherwise; prefers the answer containing 'good' (or always A)."""

    def __init__(self, always_a: bool = False) -> None:
        self.calls: list[str] = []
        self.always_a = always_a

    def __call__(self, prompts):
        self.calls.extend(prompts)
        out = []
        for p in prompts:
            if "[Answer A]" in p:
                a = re.search(r"\[Answer A\]\n(.*?)\n\[End of answer A\]", p, re.S).group(1)
                b = re.search(r"\[Answer B\]\n(.*?)\n\[End of answer B\]", p, re.S).group(1)
                winner = "A" if self.always_a or "good" in a and "good" not in b else (
                    "B" if "good" in b and "good" not in a else "tie")
                out.append(f"Rationale: r\nWinner: {winner}")
            else:
                ans = re.search(r"\[Assistant's answer\]\n(.*?)\n\[End of assistant's answer\]", p, re.S).group(1)
                s = 5 if "good" in ans else 2
                out.append(f"Rationale: r\nAccuracy: {s}\nFluency: {s}\nInstructions: {s}\nHallucination: no")
        return out


def run(tmp: Path, prompts_file: Path, backend, *extra: str):
    return judge.main(["run", "--generations", str(tmp / "gen"), "--prompts", str(prompts_file),
                       "--out-dir", str(tmp / "judge"), *extra], backend=backend)


def summarize(tmp: Path):
    return judge.main(["summarize", "--out-dir", str(tmp / "judge"), "--summary", str(tmp / "scores.json")])


def test_pointwise_run_resume_and_summary(tmp_path: Path, prompts_file: Path) -> None:
    write_gens(tmp_path / "gen", "m1", {p["id"]: "a good answer" for p in prompt_rows()} | {"qa-ur-0": ""})
    write_gens(tmp_path / "gen", "m2", {})
    fake = FakeJudge()
    counts = run(tmp_path, prompts_file, fake, "--mode", "pointwise", "--models", "m1", "m2")
    assert counts == {"total": 24, "skipped": 0, "judged": 23, "empty": 1, "unparsed": 0, "out_of_memory": 0}
    assert len(fake.calls) == 23                                                # the empty answer is not sent
    for call in fake.calls:                                                     # blind: no model name outside the answer
        rest = re.sub(r"\[Assistant's answer\].*?\[End of assistant's answer\]", "", call, flags=re.S)
        assert "m1" not in rest and "m2" not in rest
    again = FakeJudge()
    counts = run(tmp_path, prompts_file, again, "--mode", "pointwise", "--models", "m1", "m2")
    assert counts["skipped"] == 24 and again.calls == []                       # resumed: nothing left to do
    res = summarize(tmp_path)["pointwise"]
    assert res["m2"]["all"]["overall"] == 2.0 and res["m2"]["all"]["n"] == 12
    good = res["m1"]
    assert good["all"]["empty"] == 1 and good["qa/ur"]["overall"] == pytest.approx((5 + 1) / 2)
    assert good["all"]["overall"] == pytest.approx((11 * 5 + 1) / 12, abs=1e-4)
    lo, hi = good["all"]["overall_ci95"]
    assert lo <= good["all"]["overall"] <= hi
    assert good["translation"]["n"] == 4 and good["ur"]["n"] == 6


def test_regenerated_answers_replace_old_judgments(tmp_path: Path, prompts_file: Path) -> None:
    write_gens(tmp_path / "gen", "m", {})
    run(tmp_path, prompts_file, FakeJudge(), "--mode", "pointwise", "--models", "m")
    write_gens(tmp_path / "gen", "m", {p["id"]: "now good" for p in prompt_rows()})
    counts = run(tmp_path, prompts_file, FakeJudge(), "--mode", "pointwise", "--models", "m")
    assert counts["judged"] == 12                                               # new answers, new keys
    res = summarize(tmp_path)["pointwise"]["m"]["all"]
    assert res["n"] == 12 and res["overall"] == 5.0                             # only the newest judgment counts


def test_pairwise_both_orders(tmp_path: Path, prompts_file: Path) -> None:
    better = {p["id"]: "good one" for p in prompt_rows() if p["task"] != "qa"}
    write_gens(tmp_path / "gen", "cpt-sft", better)
    write_gens(tmp_path / "gen", "sft-direct", {})
    fake = FakeJudge()
    counts = run(tmp_path, prompts_file, fake, "--mode", "pairwise", "--pairs", "cpt-sft:sft-direct")
    assert counts["judged"] == 24 and len(fake.calls) == 24                    # 12 items x 2 orders
    c = summarize(tmp_path)["pairwise"]["cpt-sft vs sft-direct"]["cells"]
    assert (c["all"]["wins"], c["all"]["ties"], c["all"]["losses"]) == (8, 4, 0)
    assert c["qa"]["ties"] == 4 and c["translation/ur"]["wins"] == 2
    assert c["all"]["order_agreement_rate"] == 1.0 and c["all"]["sign_test_p"] == pytest.approx(2 / 2 ** 8)


def test_a_position_biased_judge_gives_ties(tmp_path: Path, prompts_file: Path) -> None:
    write_gens(tmp_path / "gen", "x", {p["id"]: "good" for p in prompt_rows()})
    write_gens(tmp_path / "gen", "y", {})
    run(tmp_path, prompts_file, FakeJudge(always_a=True), "--mode", "pairwise", "--pairs", "x:y")
    c = summarize(tmp_path)["pairwise"]["x vs y"]["cells"]["all"]
    assert c["ties"] == 12 and c["wins"] == 0 and c["order_agreement_rate"] == 0.0 and c["sign_test_p"] is None


def test_shards_split_the_work(tmp_path: Path, prompts_file: Path) -> None:
    write_gens(tmp_path / "gen", "m", {})
    a, b = FakeJudge(), FakeJudge()
    run(tmp_path, prompts_file, a, "--mode", "pointwise", "--models", "m", "--shard", "0/2")
    run(tmp_path, prompts_file, b, "--mode", "pointwise", "--models", "m", "--shard", "1/2")
    assert len(a.calls) == len(b.calls) == 6 and not set(a.calls) & set(b.calls)
    assert sorted(p.name for p in (tmp_path / "judge").iterdir()) == ["pointwise.shard0of2.jsonl",
                                                                      "pointwise.shard1of2.jsonl"]
    assert summarize(tmp_path)["pointwise"]["m"]["all"]["n"] == 12


def test_summary_refuses_mixed_judges(tmp_path: Path, prompts_file: Path) -> None:
    write_gens(tmp_path / "gen", "m", {})
    run(tmp_path, prompts_file, FakeJudge(), "--mode", "pointwise", "--models", "m")
    run(tmp_path, prompts_file, FakeJudge(), "--mode", "pointwise", "--models", "m", "--compute", "fp16")
    with pytest.raises(SystemExit, match="mixes judges"):
        summarize(tmp_path)


def test_missing_generations_and_bad_pairs(tmp_path: Path, prompts_file: Path) -> None:
    write_gens(tmp_path / "gen", "m", {})
    with pytest.raises(SystemExit, match="generate.py"):
        run(tmp_path, prompts_file, FakeJudge(), "--mode", "pointwise", "--models", "other")
    with pytest.raises(SystemExit, match="bad pair"):
        run(tmp_path, prompts_file, FakeJudge(), "--mode", "pairwise", "--pairs", "m:m")


class OutOfMemory(RuntimeError):
    def __init__(self) -> None:
        super().__init__("CUDA out of memory. Tried to allocate 414.00 MiB")


def test_batches_go_shortest_first_and_keep_the_input_order() -> None:
    items = ["ccc", "a", "bbbb", "dd", "e"]
    batches: list[list[str]] = []

    def gen(batch: list[str]) -> list[str]:
        batches.append(batch)
        return [x.upper() for x in batch]

    assert judge.batched_shortest_first(items, len, gen, 2) == ["CCC", "A", "BBBB", "DD", "E"]
    assert batches == [["a", "e"], ["dd", "ccc"], ["bbbb"]]


def test_a_batch_out_of_memory_is_split_down_to_one_item() -> None:
    items = ["x" * n for n in (1, 2, 3, 9)]            # anything of 9 or more characters does not fit, even alone
    sizes: list[int] = []

    def gen(batch: list[str]) -> list[str]:
        sizes.append(len(batch))
        if sum(map(len, batch)) > 4:
            raise OutOfMemory()
        return [str(len(x)) for x in batch]

    assert judge.batched_shortest_first(items, len, gen, 4) == ["1", "2", "3", None]
    assert sizes == [4, 2, 2, 1, 1]           # [1,2,3,9] fails -> [1,2] fits; [3,9] fails -> [3], [9] alone: None


def test_other_errors_are_not_swallowed() -> None:
    def gen(batch: list[str]) -> list[str]:
        raise ValueError("a bug")

    with pytest.raises(ValueError, match="a bug"):
        judge.batched_shortest_first(["a"], len, gen, 1)


def test_judgments_out_of_memory_are_recorded_and_retried(tmp_path: Path, prompts_file: Path) -> None:
    write_gens(tmp_path / "gen", "m", {p["id"]: "a good answer" for p in prompt_rows()})
    fake = FakeJudge()

    def flaky(prompts):                         # the first prompt of every call does not fit
        return [None, *fake(prompts[1:])]

    counts = run(tmp_path, prompts_file, flaky, "--mode", "pointwise", "--models", "m")
    assert counts["out_of_memory"] == 1 and counts["judged"] == 11 and counts["unparsed"] == 0
    lines = [json.loads(x) for x in (tmp_path / "judge" / "pointwise.jsonl").read_text().splitlines()]
    failed = [r for r in lines if r.get("error")]
    assert len(failed) == 1 and failed[0]["error"] == "out of memory" and failed[0]["parsed"] is None
    assert summarize(tmp_path)["pointwise"]["m"]["all"]["unparsed"] == 1
    counts = run(tmp_path, prompts_file, FakeJudge(), "--mode", "pointwise", "--models", "m")
    assert counts["skipped"] == 11 and counts["judged"] == 1                   # only the failed one again
    res = summarize(tmp_path)["pointwise"]["m"]["all"]
    assert res["unparsed"] == 0 and res["n"] == 12 and res["overall"] == 5.0


def test_sign_test_and_bootstrap() -> None:
    assert judge.sign_test(0, 0) is None and judge.sign_test(5, 5) == 1.0
    assert judge.sign_test(10, 0) == pytest.approx(2 / 1024)
    assert judge.bootstrap_ci([3.0]) is None and judge.bootstrap_ci([2.0, 2.0, 2.0]) == [2.0, 2.0]


def test_transformers_judge_runs_a_chat_model(tiny: Path) -> None:
    j = judge.TransformersJudge(str(tiny), None, quant="none", compute="fp32", max_new_tokens=4, batch_size=2,
                                cpu=True)
    out = j(["short prompt", "a much longer prompt " * 5, "third"])
    assert len(out) == 3 and all(isinstance(x, str) for x in out)
    with pytest.raises(SystemExit, match="CUDA"):
        judge.TransformersJudge(str(tiny), None, quant="4bit", cpu=True)
