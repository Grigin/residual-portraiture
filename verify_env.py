import argparse
import sys

EXPECTED_CAPABILITY = (8, 7)  # sm_87 Orin


def _checks(skip_gdn: bool):
    import torch

    yield "cuda available", lambda: torch.cuda.is_available()
    yield "device name", lambda: torch.cuda.get_device_name(0)

    def capability():
        cap = torch.cuda.get_device_capability(0)
        assert cap == EXPECTED_CAPABILITY, f"{cap} != {EXPECTED_CAPABILITY}"
        return cap

    yield "compute capability", capability

    def matmul(dtype):
        x = torch.randn(4096, 4096, device="cuda", dtype=dtype)
        out = (x @ x).float().mean()
        torch.cuda.synchronize()
        assert torch.isfinite(out), "non-finite matmul result"
        return f"{dtype} ok"

    yield "fp16 matmul", lambda: matmul(torch.float16)
    yield "bf16 matmul", lambda: matmul(torch.bfloat16)

    def sdpa():
        q = torch.randn(1, 8, 512, 64, device="cuda", dtype=torch.float16)
        o = torch.nn.functional.scaled_dot_product_attention(q, q, q)
        torch.cuda.synchronize()
        return tuple(o.shape)

    yield "scaled_dot_product_attention", sdpa

    def nf4():
        from bitsandbytes.nn import Linear4bit

        lin = Linear4bit(512, 512, bias=False, compute_dtype=torch.float16, quant_type="nf4").cuda()
        out = lin(torch.randn(4, 512, device="cuda", dtype=torch.float16))
        torch.cuda.synchronize()
        return tuple(out.shape)

    yield "bitsandbytes NF4 forward", nf4

    def fla_device():
        from fla.utils import device
        assert str(device).startswith("cuda"), f"fla fell back to {device}"
        return device

    yield "fla on cuda", fla_device

    if not skip_gdn:

        def gdn():
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule

            b, t, h, k, v = 1, 128, 4, 64, 64
            q = torch.randn(b, t, h, k, device="cuda", dtype=torch.bfloat16)
            key = torch.nn.functional.normalize(torch.randn(b, t, h, k, device="cuda", dtype=torch.bfloat16), dim=-1)
            val = torch.randn(b, t, h, v, device="cuda", dtype=torch.bfloat16)
            g = torch.nn.functional.logsigmoid(torch.randn(b, t, h, device="cuda", dtype=torch.float32))
            beta = torch.randn(b, t, h, device="cuda", dtype=torch.bfloat16).sigmoid()
            out, state = chunk_gated_delta_rule(q=q, k=key, v=val, g=g, beta=beta, output_final_state=True)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all(), "non-finite GDN output"
            return f"out {tuple(out.shape)} state {tuple(state.shape)}"

        yield "GDN triton kernel", gdn

    def qwen():
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

        assert "qwen3_5" in CONFIG_MAPPING_NAMES, "transformers lacks qwen3_5"
        return "qwen3_5, qwen3_5_moe" if "qwen3_5_moe" in CONFIG_MAPPING_NAMES else "qwen3_5"

    yield "qwen3_5 in transformers", qwen


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-gdn", action="store_true", help="skip GDN check (slow first JIT)")
    args = p.parse_args()

    import torch

    print(f"torch {torch.__version__} | cuda {torch.version.cuda} | python {sys.version.split()[0]}")
    failed = []
    for name, fn in _checks(args.skip_gdn):
        try:
            print(f"[ ok ] {name}: {fn()}")
        except Exception as e:
            print(f"[FAIL] {name}: {type(e).__name__}: {e}")
            failed.append(name)

    print("\nFAILED: " + ", ".join(failed) if failed else "\nall checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
