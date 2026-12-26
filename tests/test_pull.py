"""Tests for hub/pull.py with a tiny random Qwen and tiny adapters made here: the rebuilt merged models equal a direct
merge, the token rows are put in, and the published sha256 checks are applied."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.models import BASE_MODEL, BASE_REVISION  # noqa: E402
from hub import pull, upload  # noqa: E402

TARGETS = ["q_proj", "v_proj"]


@pytest.fixture(scope="module")
def made(tmp_path_factory) -> dict[str, Path]:
    """A tiny base model, a CPT adapter on it, and an SFT adapter with token rows on the merged CPT model."""
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save_file
    try:
        tok = transformers.AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=True)
    except OSError:
        pytest.skip("Qwen/Qwen2.5-0.5B tokenizer not in the local Hugging Face cache")
    root = tmp_path_factory.mktemp("pull")
    config = transformers.Qwen2Config(vocab_size=151_936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                                      tie_word_embeddings=True)
    torch.manual_seed(0)
    transformers.Qwen2ForCausalLM(config).save_pretrained(root / "base")
    tok.save_pretrained(root / "base")

    def adapter(start: Path, out: Path) -> None:
        model = transformers.AutoModelForCausalLM.from_pretrained(start, dtype=torch.float32)
        peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=TARGETS))
        for name, p in peft_model.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(p, std=0.05)       # B starts at zero; make the adapter do something
        peft_model.save_pretrained(out)

    adapter(root / "base", root / "cpt")
    cpt_model = pull.merge_cpt(str(root / "base"), None, root / "cpt")
    pull.save_merged(cpt_model, str(root / "base"), None, root / "cpt-merged")
    adapter(root / "cpt-merged", root / "sft")
    ids = torch.tensor([151644, 151645])
    save_file({"ids": ids, "rows": torch.randn(2, 32)}, str(root / "sft" / upload.ROWS_FILE))
    gen = transformers.GenerationConfig(eos_token_id=[151645, 151643], pad_token_id=151643)
    gen.save_pretrained(root / "sft")
    tok.save_pretrained(root / "sft")
    return {"root": root, "base": root / "base", "cpt": root / "cpt", "sft": root / "sft"}


def fake_fetch(sources: dict[str, Path]):
    def fetch(repo: str, names: tuple[str, ...], dest: Path) -> str:
        key = "cpt" if repo.endswith("cpt-lora") else "sft"
        dest.mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.copy2(sources[key] / name, dest / name)
        return f"rev-{key}"
    return fetch


def test_pull_rebuilds_both_runs(made: dict[str, Path], tmp_path: Path) -> None:
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM
    runs = tmp_path / "runs"
    fetch = fake_fetch({"cpt": made["cpt"], "sft": made["sft"]})
    hashes = {"chat": {}, "cpt": {"adapter_model.safetensors": upload.sha256(made["cpt"] / "adapter_model.safetensors")},
              "sft": {}}
    cpt = pull.pull_run("cpt-u75", "someone", runs, hashes, base=str(made["base"]), base_revision=None, fetch=fetch)
    assert cpt["final"]["adapter_model.safetensors"] == "match" and cpt["revision"] == "rev-cpt"
    sft = pull.pull_run("cpt-sft", "someone", runs, hashes, base=str(made["base"]), base_revision=None, fetch=fetch)
    assert json.loads((runs / "cpt-sft" / "pulled.json").read_text())["repo"] == "someone/qwen2.5-0.5b-urdu-en-sft-lora"
    assert set(sft["merged_vs_published_chat_model"].values()) == {"not recorded"}

    # cpt-u75/merged: base + CPT adapter, merged, bf16
    base = AutoModelForCausalLM.from_pretrained(made["base"], dtype=torch.float32)
    want_cpt = PeftModel.from_pretrained(base, str(made["cpt"])).merge_and_unload().to(torch.bfloat16)
    got_cpt = AutoModelForCausalLM.from_pretrained(runs / "cpt-u75" / "merged")
    assert got_cpt.dtype == torch.bfloat16
    for name, t in want_cpt.state_dict().items():
        assert torch.equal(t, got_cpt.state_dict()[name]), name

    # cpt-sft/merged: the CPT model in fp32 with the token rows put in, + SFT adapter, merged, bf16 (the card's code)
    start = AutoModelForCausalLM.from_pretrained(runs / "cpt-u75" / "merged", dtype=torch.float32)
    rows = load_file(str(made["sft"] / upload.ROWS_FILE))
    with torch.no_grad():
        start.get_input_embeddings().weight[rows["ids"]] = rows["rows"]
    want = PeftModel.from_pretrained(start, str(made["sft"])).merge_and_unload().to(torch.bfloat16)
    got = AutoModelForCausalLM.from_pretrained(runs / "cpt-sft" / "merged")
    for name, t in want.state_dict().items():
        assert torch.equal(t, got.state_dict()[name]), name
    emb = got.get_input_embeddings().weight          # the adapter is on q/v only: the rows are the trained ones
    assert torch.equal(emb[rows["ids"]], rows["rows"].to(torch.bfloat16))
    assert list(got.generation_config.eos_token_id) == [151645, 151643]
    assert got.config.pad_token_id == 151643      # as TRL left it on the trained model


def test_pull_stops_on_a_changed_download(made: dict[str, Path], tmp_path: Path) -> None:
    fetch = fake_fetch({"cpt": made["cpt"], "sft": made["sft"]})
    hashes = {"chat": {}, "cpt": {"adapter_model.safetensors": "0" * 64}, "sft": {}}
    with pytest.raises(SystemExit, match="differ"):
        pull.pull_run("cpt-u75", "someone", tmp_path / "runs", hashes, base=str(made["base"]), base_revision=None,
                      fetch=fetch)


def test_published_hashes_come_from_the_hub_check() -> None:
    hashes = pull.published_hashes(pull.CHECK, "noorfatima4428")
    assert len(hashes["chat"]["model.safetensors"]) == 64
    assert set(hashes) == {"chat", "cpt", "sft"} and upload.ROWS_FILE in hashes["sft"]
