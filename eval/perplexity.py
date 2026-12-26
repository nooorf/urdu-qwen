"""Step 9: held-out perplexity of each model, Urdu and English.

    python eval/perplexity.py --models base instruct cpt-u50 cpt-u75 cpt-u100 sft-direct cpt-sft
    python eval/perplexity.py --models base --data-dir /kaggle/input/urdu-qwen-cpt/cpt --out-dir /kaggle/working/results/ppl

Data: the held-out test streams of Step 3 (data/cpt/heldout/test_ur.bin from A1 test.txt, test_en.bin from FineWeb
test; 1M Qwen tokens each, never trained on). Each stream is cut into blocks of --seq-len tokens (the CPT length);
every token after the first of a block is predicted from the block before it, as in CPT validation. All models share
Qwen's tokenizer, so per-token perplexities compare directly.

Writes <out-dir>/<model>.json: per language the tokens scored, mean loss (nats per token) and perplexity, with the
model's spec, the sha256 of the stream scored (checked against the Step 3 manifest if present), precision, versions and GPU. --langs scores only some
languages (on the VM the Urdu stream cannot be rebuilt: A1 test.txt is not there); the file then holds only those.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.models import DTYPES, device, load, resolve, run_info  # noqa: E402

log = logging.getLogger("perplexity")
LANGS = ("ur", "en")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True, help="model IDs or name=path[@revision] (eval/models.py)")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs", help="where trained runs are (<name>/merged)")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "cpt", help="Step 3 output (heldout/, manifest.json)")
    p.add_argument("--split", choices=["test", "val"], default="test")
    p.add_argument("--langs", nargs="+", choices=LANGS, default=list(LANGS), help="the languages to score")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=4, help="blocks per forward pass (logits are 0.6 GB per block in fp32)")
    p.add_argument("--max-blocks", type=int, help="first N blocks of each stream only (smoke tests)")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "ppl")
    p.add_argument("--overwrite", action="store_true", help="recompute a model whose results file exists")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--dtype", choices=DTYPES, default="auto",
                   help="auto: bf16 on GPUs with native bf16, else fp32 (session5 ran fp32 on the T4)")
    return p.parse_args(argv)


def stream_sha256(data_dir: Path, key: str) -> str:
    """sha256 of the stream as scored, checked against the Step 3 manifest when there is one (on the VM the English
    streams were rebuilt without the manifest; their sha256 matches results/cpt_data.json)."""
    digest = hashlib.sha256((data_dir / "heldout" / f"{key}.bin").read_bytes()).hexdigest()
    path = data_dir / "manifest.json"
    if path.exists():
        expected = json.loads(path.read_text(encoding="utf-8")).get("heldout", {}).get(key, {}).get("sha256")
        if expected and expected != digest:
            raise SystemExit(f"{data_dir}/heldout/{key}.bin: sha256 {digest[:12]} does not match manifest.json ({expected[:12]})")
    return digest


def score_stream(model: Any, path: Path, seq_len: int, batch_size: int, max_blocks: int | None,
                 dev: str) -> dict[str, Any]:
    """Summed next-token loss over every full block of the stream."""
    import torch
    from train.data import PackedBlocks
    blocks = PackedBlocks(path, seq_len, max_blocks)
    total, scored = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(blocks), batch_size):
            ids = torch.stack([blocks[i]["input_ids"] for i in range(start, min(start + batch_size, len(blocks)))])
            ids = ids.to(dev)
            out = model(input_ids=ids, labels=ids)
            n = ids.shape[0] * (seq_len - 1)            # no padding: the mean is over exactly these tokens
            total += float(out.loss) * n
            scored += n
    loss = total / scored
    return {"blocks": len(blocks), "tokens_scored": scored, "loss": loss, "ppl": math.exp(loss)}


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from train.runinfo import environment, write_json
    specs = [resolve(m, args.runs_dir) for m in args.models]
    dev = device(args.cpu)
    results: dict[str, Any] = {}
    for spec in specs:
        out = args.out_dir / f"{spec.name}.json"
        if out.exists() and not args.overwrite:
            log.info("%s exists; skipping %s (--overwrite to recompute)", out, spec.name)
            continue
        model, _ = load(spec, args.cpu, args.dtype)
        record: dict[str, Any] = {"model": run_info(spec, model), "split": args.split, "seq_len": args.seq_len,
                                  "max_blocks": args.max_blocks, "languages": {}}
        for lang in args.langs:
            key = f"{args.split}_{lang}"
            t0 = time.perf_counter()
            r = score_stream(model, args.data_dir / "heldout" / f"{key}.bin", args.seq_len, args.batch_size,
                             args.max_blocks, dev)
            r["sha256"] = stream_sha256(args.data_dir, key)
            r["seconds"] = round(time.perf_counter() - t0, 1)
            record["languages"][lang] = r
            log.info("%s %s: ppl %.3f (loss %.4f over %s tokens)", spec.name, key, r["ppl"], r["loss"],
                     f"{r['tokens_scored']:,}")
        record["environment"] = environment()
        write_json(out, record)
        results[spec.name] = record
        del model
    return results


if __name__ == "__main__":
    main()
