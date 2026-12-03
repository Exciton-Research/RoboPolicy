"""Build portable native tokenizer assets from the checksum-pinned OpenPI tokenizer."""

import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from .artifacts import sha256, write_json

TOKENIZER_URL = "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model"
TOKENIZER_SHA256 = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"


def convert_tokenizer(source, output):
    import sentencepiece
    from tokenizers.processors import TemplateProcessing
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    from transformers.convert_slow_tokenizer import GemmaConverter, GemmaSentencePieceExtractor

    if sha256(source) != TOKENIZER_SHA256:
        raise ValueError("PI05 tokenizer differs from the pinned OpenPI SentencePiece model")

    class Extractor(GemmaSentencePieceExtractor):
        def __init__(self, model):
            # Transformers 5.22.2's Gemma extractor still expects the pre-refactor
            # SentencePiece attribute. Keep the fix local to this conversion.
            self.sp = sentencepiece.SentencePieceProcessor(model_file=str(model))

    class Converter(GemmaConverter):
        SpmExtractor = Extractor

    original = SimpleNamespace(
        vocab_file=str(source),
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
        add_prefix_space=False,
    )
    backend = Converter(original).converted()
    backend.post_processor = TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", 2)])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        padding_side="right",
        model_max_length=200,
        split_special_tokens=True,
    )
    tokenizer.save_pretrained(output)
    loaded = AutoTokenizer.from_pretrained(str(output), local_files_only=True)
    native = sentencepiece.SentencePieceProcessor(model_file=str(source))
    prompts = [
        "Task: pick up the black bowl, State: 0 125 -1 255;\nAction: ",
        "place the bowl on the stove",
        "red blue milk cereal",
        "mars 地球 café robot\n arm\t hand",
        "",
        "  repeated    spaces",
        "😀 🤖 <bos> <eos> <pad>",
        "Task: " + "long instruction " * 100,
    ]
    for text in prompts:
        expected = native.encode(text, add_bos=True)[:200]
        actual = loaded(text, max_length=200, truncation=True, padding="max_length")
        if actual["input_ids"][: len(expected)] != expected or actual["attention_mask"] != [
            1
        ] * len(expected) + [0] * (200 - len(expected)):
            raise ValueError("Converted PI05 tokenizer does not match canonical SentencePiece IDs")
    return {
        "status": "passed",
        "canonical_prompt_checks": len(prompts),
        "bos_id": 2,
        "pad_id": 0,
        "max_length": 200,
    }


def download_tokenizer(output):
    """Download data only; no gated model weights, uploads or credential changes."""
    output = Path(output).expanduser().absolute()
    if output.exists():
        raise ValueError("Tokenizer assets are immutable; choose a fresh output directory")
    data = output / "data"
    data.mkdir(parents=True)
    report = {
        "schema": "robopolicy-pretrained-source-v1",
        "assets_only": True,
        "complete": False,
        "source_url": TOKENIZER_URL,
        "original_sha256": TOKENIZER_SHA256,
        "license": "gemma",
    }
    write_json(output / "pretrained-source.json", report)
    source = output / "paligemma_tokenizer.model"
    with urllib.request.urlopen(TOKENIZER_URL, timeout=60) as response:
        source.write_bytes(response.read(16 * 1024 * 1024))
    if sha256(source) != TOKENIZER_SHA256:
        raise ValueError("Published OpenPI tokenizer checksum mismatch")
    for name, url in {
        "GEMMA_TERMS.txt": "https://gemma.ai/resources/terms.md.txt",
        "GEMMA_PROHIBITED_USE.txt": "https://gemma.ai/resources/prohibited-use.md.txt",
    }.items():
        with urllib.request.urlopen(url, timeout=60) as response:
            contents = response.read(256_001)
        if len(contents) > 256_000 or not contents.startswith(b"#"):
            raise ValueError("Expected bounded official Gemma terms in Markdown")
        (data / name).write_bytes(contents)
    started = time.monotonic()
    parity = convert_tokenizer(source, data)
    write_json(
        data / "config.json",
        {
            "type": "pi05-tokenizer",
            "source_url": TOKENIZER_URL,
            "original_sha256": TOKENIZER_SHA256,
        },
    )
    report.update(
        complete=True,
        conversion=parity,
        downloaded_files={p.name: sha256(p) for p in sorted(data.iterdir()) if p.is_file()},
        conversion_seconds=round(time.monotonic() - started, 2),
    )
    write_json(output / "pretrained-source.json", report)
    return report
