import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from synthetic import INVALID, N_RESERVED, TOKENIZER_SIZE, VOCAB, WIDTH, checkpoint, draw, tokenizer, train

from lm_training_audit import audit, cli, hub, rows
from lm_training_audit.tensors import _has_head, _pick, find_embedding

try:
    import torch
except ImportError:
    torch = None
try:
    import tokenizers
except ImportError:
    tokenizers = None


def run(*argv) -> dict:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli.main([*argv, "--json"])
    if code:
        raise AssertionError(f"exit code {code}")
    return json.loads(out.getvalue())


class Rows(unittest.TestCase):
    def test_candidate_groups(self):
        groups = rows.candidate_groups(tokenizer(), VOCAB)
        self.assertEqual(groups["padding"], list(range(TOKENIZER_SIZE, VOCAB)))
        self.assertEqual(groups["reserved"], list(range(257, 257 + N_RESERVED)))
        self.assertEqual(groups["invalid-bytes"], INVALID)

    def test_byte_fallback(self):
        vocab = {f"<0x{b:02X}>": 3 + b for b in range(256)}
        self.assertEqual(rows.invalid_byte_ids({"model": {"vocab": vocab}}), [3 + b for b in rows.INVALID_UTF8_BYTES])

    def test_no_bytes(self):
        self.assertEqual(rows.invalid_byte_ids({"model": {"vocab": {"a": 0}}}), [])

    @unittest.skipUnless(tokenizers, "needs tokenizers")
    def test_unreachable(self):
        self.assertEqual(rows.unreachable_ids(tokenizer()), [256])


class Checkpoints(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.w0 = draw()

    def test_read_rows(self):
        for dtype, tol in (("F32", 1e-7), ("F16", 1e-3), ("BF16", 1e-2)):
            src = hub.LocalSource(checkpoint(self.dir / dtype, self.w0, dtype))
            emb, has_head = find_embedding(src)
            self.assertTrue(has_head)
            self.assertEqual(emb.shape, (VOCAB, WIDTH))
            ids = [299, 3, 4, 150, 5]
            np.testing.assert_allclose(emb.take(ids), self.w0[ids], rtol=tol, atol=1e-6)

    @unittest.skipUnless(torch, "needs torch")
    def test_read_torch_archive(self):
        d = self.dir / "bin"
        checkpoint(d, self.w0)
        (d / "model.safetensors").unlink()
        state = {
            "model.embed_tokens.weight": torch.tensor(self.w0, dtype=torch.float16),
            "lm_head.weight": torch.zeros(3, 3),
        }
        torch.save(state, d / "pytorch_model.bin")
        emb, has_head = find_embedding(hub.LocalSource(d))
        self.assertTrue(has_head)
        np.testing.assert_allclose(emb.take([0, 290]), self.w0[[0, 290]], rtol=1e-3, atol=1e-6)

    @unittest.skipUnless(torch, "needs torch")
    def test_torch_archive_with_tied_head(self):
        # Older transformers save a tied head as a second view of the embedding's storage (GPT-2 .bin files).
        d = self.dir / "tied-bin"
        checkpoint(d, self.w0)
        (d / "model.safetensors").unlink()
        emb = torch.tensor(self.w0, dtype=torch.float16)
        torch.save({"transformer.wte.weight": emb, "lm_head.weight": emb}, d / "pytorch_model.bin")
        _, has_head = find_embedding(hub.LocalSource(d))
        self.assertFalse(has_head)
        torch.save({"transformer.wte.weight": emb, "lm_head.weight": emb.clone()}, d / "pytorch_model.bin")
        _, has_head = find_embedding(hub.LocalSource(d))
        self.assertTrue(has_head)

    def test_output_head_keys(self):
        self.assertTrue(_has_head(["model.tok_embeddings.weight", "model.output.weight"]))
        self.assertTrue(_has_head(["gpt_neox.embed_in.weight", "embed_out.weight"]))
        self.assertFalse(_has_head(["model.embed_tokens.weight", "model.layers.0.attention.output.weight"]))

    def test_embedding_keys(self):
        self.assertEqual(_pick(["h.0.mlp.weight", "word_embeddings.weight"]), "word_embeddings.weight")
        self.assertEqual(_pick(["decoder.embed_tokens.weight"]), "decoder.embed_tokens.weight")
        self.assertIsNone(_pick(["wpe.weight"]))
        self.assertEqual(
            _pick(["model.layers.61.embed_tokens.weight", "model.embed_tokens.weight"]), "model.embed_tokens.weight"
        )

    def test_tied(self):
        tied = audit.open_checkpoint(hub.LocalSource(checkpoint(self.dir / "t", self.w0, tied=True)))
        self.assertTrue(tied.tied)
        self.assertEqual(tied.groups, [])
        # No key in the config: tied unless the weights have a separate head.
        self.assertTrue(
            audit.open_checkpoint(hub.LocalSource(checkpoint(self.dir / "n", self.w0, tied=None, head=False))).tied
        )
        self.assertFalse(audit.open_checkpoint(hub.LocalSource(checkpoint(self.dir / "h", self.w0, tied=None))).tied)

    def test_screen(self):
        out = run("screen", str(checkpoint(self.dir, train(self.w0, 1.2))))
        verdicts = {g["name"]: g["verdict"] for g in out["groups"]}
        self.assertEqual(verdicts, {"padding": "readable", "reserved": "readable", "invalid-bytes": "readable"})

    def test_read_against_recipe(self):
        # rho = 0.1 * 1e-3 * 12000 = 1.2
        (self.dir / "recipe.toml").write_text(
            "weight_decay = 0.1\n[init]\nsigma = 0.02\n[[phase]]\nsteps = 12000\nstart = 1e-3\n"
        )
        w = train(self.w0, -12000 * math.log1p(-1e-4))
        out = run("read", str(checkpoint(self.dir / "c", w)), "--recipe", str(self.dir / "recipe.toml"))
        self.assertEqual(len(out["readings"]), 3)
        for r in out["readings"]:
            self.assertEqual(r["comparison"]["verdict"], "match", r)

    def test_read_against_reference(self):
        ref = checkpoint(self.dir / "step0", self.w0)
        ckpt = checkpoint(self.dir / "final", train(self.w0, 0.8))
        out = run("read", str(ckpt), "--reference", str(ref), "--all-rows")
        readings = {r["group"]: r for r in out["readings"]}
        self.assertEqual(readings["aligned"]["rows"], len(INVALID) + 1 + N_RESERVED + VOCAB - TOKENIZER_SIZE)
        for r in readings.values():
            self.assertAlmostEqual(r["rho_hat"], 0.8, places=6)

    def test_compare(self):
        a = checkpoint(self.dir / "a", train(self.w0, 0.5))
        b = checkpoint(self.dir / "b", train(self.w0, 0.9, seed=2))
        out = run("compare", str(a), str(b))
        for g in out["groups"].values():
            self.assertEqual(g["draw"], "same")
            self.assertAlmostEqual(g["decay_a_to_b"], 0.4, places=6)
        other = checkpoint(self.dir / "o", train(draw(seed=5), 0.9))
        for g in run("compare", str(a), str(other))["groups"].values():
            self.assertEqual(g["draw"], "independent")

    def test_rho_command(self):
        (self.dir / "r.toml").write_text("weight_decay = 0.1\n[[phase]]\nsteps = 10\nstart = 1e-3\n")
        self.assertAlmostEqual(run("rho", str(self.dir / "r.toml"))["rho"], 1e-3)


if __name__ == "__main__":
    unittest.main()
