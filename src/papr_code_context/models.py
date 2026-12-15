"""Pinned profiles. Neither initializing the hook nor opening a repo fetches weights."""

import hashlib
import json
import threading
from pathlib import Path

import numpy as np

PREFIX = "Instruct: Given a code search query about a repository, retrieve the source code file that must be read or edited\nQuery:"
SMALL = "papr-ai/papr-embed-code-1-0.6b"
LARGE = "papr-ai/papr-embed-code-1-4b"
REV = "a6aa3453a8a3c6959ac1807af479c05eff0efb79"
REV4 = "1c7d4003c610eea8310ac2f7966db3650a2f4dd3"
WEIGHT = "onnx/model_quantized.onnx"
HASHES = {
    "tokenizer.json": "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
    WEIGHT: "ee1bc67100688d06a57887958dd8cf3118b91ace5bae7a1d38d220cca4cdfb07",
}


def fetch_small():
    """Explicit download: ~1.13 GB. Never fetch the FP32 or CoreML variant."""
    from huggingface_hub import snapshot_download

    path = Path(
        snapshot_download(
            repo_id=SMALL,
            revision=REV,
            token=False,
            allow_patterns=["config.json", "tokenizer.json", WEIGHT],
        )
    )
    verify_small(path)
    return path


def verify_small(path):
    for f, digest in HASHES.items():
        with (Path(path) / f).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected {f}; check the pinned revision")


def normalize(v, dim):
    v = np.asarray(v, dtype=np.float32)
    if v.shape != (dim,) or not np.isfinite(v).all():
        raise ValueError("Invalid vector")
    size = float(np.linalg.norm(v))
    if not np.isfinite(size) or size <= 0:
        raise ValueError("Zero or invalid vector")
    return v / size


class Local:
    dim = 1024
    identity = SMALL + "@" + REV + ":int8-eos:last:l2"

    def __init__(self, directory):
        self.path = Path(directory).expanduser().resolve(strict=True)
        self.lock = threading.Lock()
        self.session = None
        self.tok = None
        cfg = json.loads((self.path / "config.json").read_text())
        if (
            cfg.get("hidden_size") != self.dim
            or cfg.get("model_type") != "qwen3"
            or cfg.get("eos_token_id") != 151643
            or not (self.path / WEIGHT).is_file()
        ):
            raise ValueError("Expected the 0.6B INT8 snapshot")
        self.eos = cfg["eos_token_id"]

    def ids(self, text):
        if self.tok is None:
            from tokenizers import Tokenizer

            self.tok = Tokenizer.from_file(str(self.path / "tokenizer.json"))
            self.tok.no_truncation()
            self.tok.no_padding()
        return self.tok.encode(text, add_special_tokens=False).ids

    def embed(self, text, *, query=False):
        if not text.strip():
            raise ValueError("Empty text")
        ids = self.ids(PREFIX + text if query else text)[: 511 if query else 1023] + [self.eos]
        x = np.asarray([ids], dtype=np.int64)
        with self.lock:
            if self.session is None:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 3
                self.session = ort.InferenceSession(
                    str(self.path / WEIGHT), opts, providers=["CPUExecutionProvider"]
                )
            hidden = self.session.run(
                ["last_hidden_state"], {"input_ids": x, "attention_mask": np.ones_like(x)}
            )[0]
        return normalize(hidden[0, -1], self.dim)


class Large:
    """Optional, separately provisioned snapshot. No automatic weights or remote code."""

    dim = 2560
    identity = LARGE + "@" + REV4 + ":sentence-transformers:last:l2"

    def __init__(self, directory):
        from sentence_transformers import SentenceTransformer

        path = Path(directory).expanduser().resolve(strict=True)
        cfg = json.loads((path / "config_sentence_transformers.json").read_text())
        if (
            cfg["prompts"].get("code_query") != PREFIX
            or cfg.get("default_prompt_name") is not None
            or cfg["prompts"].get("document") != ""
        ):
            raise ValueError("Expected pinned 4B prompt config")
        if not json.loads((path / "1_Pooling/config.json").read_text()).get(
            "pooling_mode_lasttoken"
        ):
            raise ValueError("Expected last-token pooling")
        self.model = SentenceTransformer(
            str(path),
            trust_remote_code=False,
            local_files_only=True,
            model_kwargs={"use_safetensors": True},
        )
        if self.model.get_sentence_embedding_dimension() != self.dim:
            raise ValueError("Wrong model dimension")
        self.model.max_seq_length = 1024

    def ids(self, text):
        return self.model.tokenizer.encode(text, add_special_tokens=False)

    def embed(self, text, *, query=False):
        if not text.strip():
            raise ValueError("Empty text")
        return normalize(
            self.model.encode(
                text,
                prompt=PREFIX if query else "",
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            self.dim,
        )
