"""Add test-only exports to a pinned official checkout. Never change verifier rules."""
import pathlib, sys
root=pathlib.Path(sys.argv[1])
here=pathlib.Path(__file__).resolve().parent
mine=root/"zk-pow/src/v4/api/mine.rs"
s=mine.read_text(encoding="utf-8")
start=s.index("pub fn mine(")
end=s.index("#[cfg(test)]",start)
fn=s[start:end].strip().replace("pub fn mine(","pub fn ada_candidate(" ,1)
old="if verify_plain_proof(header, &proof, None).is_ok() {\n            return Ok(proof);\n        }"
assert fn.count(old)==1, "upstream generator changed"
fn=fn.replace(old,"return Ok(proof);")
assert "pub fn ada_candidate(" not in s
mine.write_text(s+"\n// Local benchmark export; original mining function unchanged.\n"+fn+"\n",encoding="utf-8")
verify=root/"zk-pow/src/v4/api/verify.rs"
s=verify.read_text(encoding="utf-8")
assert "pub fn ada_bridge_record(" not in s
verify.write_text(s+"\n"+(here/"official_export.rs").read_text(encoding="utf-8"),encoding="utf-8")
dest=root/"zk-pow/examples/ada_v4_bridge.rs"
dest.parent.mkdir(parents=True,exist_ok=True)
dest.write_text((here/"official_cli.rs").read_text(encoding="utf-8"),encoding="utf-8")

# Clone the pinned quantizer, replacing only the noise GEMM input. The verifier
# still calls the original noisy_quantize. Both paths retain all official BF16 ops.
quant=root/"zk-pow/src/v4/api/quantization.rs"
s=quant.read_text(encoding="utf-8")
start=s.index("    pub(crate) fn noisy_quantize(")
end=s.index("\n    }\n}",start)+len("\n    }")
fn=s[start:end].replace("fn noisy_quantize(","fn noisy_quantize_external25(",1)
old="        let noise = self.device.matmul_fp8(e, f, None, num_rows, k, r)?;"
assert fn.count(old)==1
fn=fn.replace("        norms: &[(u16, u16)],","        norms: &[(u16, u16)],\n        external: &[f32],",1)
fn=fn.replace(old,'        ensure!(external.len()==num_rows*k,"external noise shape");\n        let noise=external;')
assert "external: &[f32]" in fn and "let noise=external;" in fn
quant.write_text(s[:end]+"\n\n"+fn+s[end:],encoding="utf-8")
