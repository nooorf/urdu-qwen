"""Rebuild the published runs from the Hub on another machine: runs/cpt-u75 and runs/cpt-sft (final/ and merged/).

    python hub/pull.py --user noorfatima4428                     # both runs
    python hub/pull.py --user noorfatima4428 --runs cpt-u75      # the CPT model only

Step 11 published the CPT adapter, the SFT adapter and the merged chat model (hub/upload.py). Only the adapters are
downloaded (the merged model is 1 GB); merged/ is rebuilt from them as the SFT card's code does, which `hub/upload.py
check` found identical to the trained merged model, tensor for tensor:
    cpt-u75/merged   Qwen2.5-0.5B at the pinned revision (fp32) + the CPT adapter, merged, saved in bf16 (as
                     train/cpt.py --merge saved it) with the base tokenizer. cpt-sft started from this model.
    cpt-sft/merged   cpt-u75/merged in fp32, with the trained <|im_start|>/<|im_end|> embedding rows put in, + the SFT
                     adapter, merged, saved in bf16, with the SFT repo's tokenizer and generation config.
Every downloaded file, and the rebuilt chat model's files, are checked against the sha256 that results/hub_check.json
recorded at upload: a matching model.safetensors means the rebuilt chat model is the published one, bit for bit.

final/ gets the published adapter files. The training records (config.json, log.jsonl, metrics.json) are not on the
Hub: copy them from the machine that fetched them from Kaggle. Each run folder gets pulled.json, which records the
repos, their revisions and the sha256 checks.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hub.upload import (ADAPTER_FILES, BASE, CPT_RUN, MERGED_FILES, ROWS_FILE, SFT_RUN, TOKENIZER_FILES,  # noqa: E402
                        read_json, repo_id, sha256)
from train.cpt import BASE_REVISION  # noqa: E402

log = logging.getLogger("pull")

CHECK = ROOT / "results" / "hub_check.json"
# run -> (repo key in hub/upload.py REPOS, files of its final/ folder)
FINAL_FILES = {CPT_RUN: ("cpt", ADAPTER_FILES),
               SFT_RUN: ("sft", (*ADAPTER_FILES, ROWS_FILE, "generation_config.json", *TOKENIZER_FILES))}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--user", required=True, help="the Hugging Face user the repos were pushed to")
    p.add_argument("--runs", nargs="+", choices=[CPT_RUN, SFT_RUN], default=[CPT_RUN, SFT_RUN])
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    p.add_argument("--check", type=Path, default=CHECK, help="sha256 of the published files (hub/upload.py check)")
    p.add_argument("--force", action="store_true", help="rebuild a merged/ folder that already exists")
    args = p.parse_args(argv)
    if SFT_RUN in args.runs and CPT_RUN not in args.runs and not (args.runs_dir / CPT_RUN / "merged").is_dir():
        args.runs.insert(0, CPT_RUN)        # cpt-sft is built on top of cpt-u75/merged
    return args


def published_hashes(check: Path, user: str) -> dict[str, dict[str, str]]:
    """sha256 of every published file, by repo key (chat, cpt, sft), as staged and uploaded."""
    repos = read_json(check)["stage_manifest"]["repos"]
    from hub.upload import REPOS
    return {key: repos.get(repo_id(user, key), {}) for key in REPOS}


def verify(folder: Path, names: tuple[str, ...], expected: dict[str, str]) -> dict[str, str]:
    """Each file's sha256 against the published one: 'match', 'differs' or 'not recorded'. A differing download
    stops the pull; a differing rebuilt file is reported (the caller decides)."""
    out = {}
    for name in names:
        want = expected.get(name)
        out[name] = "not recorded" if want is None else ("match" if sha256(folder / name) == want else "differs")
    return out


def download(repo: str, names: tuple[str, ...], dest: Path) -> str:
    """The named files of a Hub model repo at its current revision, copied into dest; returns the revision."""
    from huggingface_hub import HfApi, hf_hub_download
    revision = HfApi().model_info(repo).sha
    dest.mkdir(parents=True, exist_ok=True)
    for name in names:
        (dest / name).unlink(missing_ok=True)   # cache files can be read-only; copyfile does not copy the mode
        shutil.copyfile(hf_hub_download(repo, name, revision=revision), dest / name)
    return revision


def merge_cpt(base: str, revision: str | None, adapter: Path) -> Any:
    """Base (fp32) + CPT adapter, merged, in bf16: what train/cpt.py --merge saved."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(base, revision=revision, dtype=torch.float32)
    merged = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    merged.config.use_cache = True
    return merged.to(torch.bfloat16)


def merge_sft(cpt_merged: Path, adapter: Path) -> Any:
    """CPT model (fp32) with the trained token rows put in, + SFT adapter, merged, in bf16: what train/sft.py --merge
    saved, and what the SFT card's code builds."""
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, GenerationConfig
    model = AutoModelForCausalLM.from_pretrained(str(cpt_merged), dtype=torch.float32)
    rows = load_file(str(adapter / ROWS_FILE))
    with torch.no_grad():
        model.get_input_embeddings().weight[rows["ids"]] = rows["rows"].to(torch.float32)
    merged = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    merged.config.use_cache = True
    merged.generation_config = GenerationConfig.from_pretrained(str(adapter))
    merged.config.pad_token_id = merged.generation_config.pad_token_id   # TRL set it on the trained model
    return merged.to(torch.bfloat16)


def save_merged(model: Any, tokenizer_src: str, revision: str | None, out: Path) -> None:
    from transformers import AutoTokenizer
    if out.exists():
        shutil.rmtree(out)
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(tokenizer_src, revision=revision).save_pretrained(out)


def pull_run(run: str, user: str, runs_dir: Path, expected: dict[str, dict[str, str]], force: bool = False,
             base: str = BASE, base_revision: str | None = BASE_REVISION,
             fetch: Any = download) -> dict[str, Any]:
    """Downloads final/ and builds merged/ for one run; returns what pulled.json records. `base` and `fetch` are
    parameters so the tests can use a tiny local model and local adapter folders."""
    from train.runinfo import write_json
    key, names = FINAL_FILES[run]
    run_dir = runs_dir / run
    final = run_dir / "final"
    repo = repo_id(user, key)
    revision = fetch(repo, names, final)
    downloaded = verify(final, names, expected[key])
    if "differs" in downloaded.values():
        raise SystemExit(f"{repo}: {downloaded} -- the Hub files differ from the ones uploaded in Step 11")
    record: dict[str, Any] = {"repo": repo, "revision": revision, "final": downloaded}
    merged = run_dir / "merged"
    if merged.is_dir() and not force:
        log.info("%s exists; not rebuilt (--force to rebuild)", merged)
        record["merged"] = "kept (already there)"
    elif run == CPT_RUN:
        save_merged(merge_cpt(base, base_revision, final), base, base_revision, merged)
        record["merged"] = f"{base}@{base_revision} (fp32) + {repo} adapter, merged, bf16"
    else:
        save_merged(merge_sft(runs_dir / CPT_RUN / "merged", final), str(final), None, merged)
        record["merged"] = (f"{CPT_RUN}/merged (fp32) + token rows + {repo} adapter, merged, bf16")
        record["merged_vs_published_chat_model"] = verify(merged, MERGED_FILES, expected["chat"])
    write_json(run_dir / "pulled.json", record)
    return record


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    expected = published_hashes(args.check, args.user)
    out = {}
    for run in args.runs:
        out[run] = pull_run(run, args.user, args.runs_dir, expected, args.force)
        log.info("%s: %s", run, out[run])
    chat = out.get(SFT_RUN, {}).get("merged_vs_published_chat_model", {})
    if chat and chat.get("model.safetensors") != "match":
        log.warning("the rebuilt chat model's weights file differs from the published one: %s", chat)
    return out


if __name__ == "__main__":
    main()
