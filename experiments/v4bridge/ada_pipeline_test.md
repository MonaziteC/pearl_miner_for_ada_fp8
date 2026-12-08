# Pearl Ada online pipeline test (Windows SM89, cert v4)

Base Rust client: `cc34b77a9e154c1d44bab64d23879c7edca8c8b5` (production 1.1, tree
`eb291a40c630277725e990fafe189b7d2d79e493`). Verifier pin remains
`c205b5e5737f4ba5a82b37464a9b46d1860519a9`. No public CI is implied.

## Build only the Rust app

On the authorized Windows builder, use the matching 64-bit MSVC Rust
toolchain and an isolated checkout of the exact verifier commit:

```powershell
python experiments/v4bridge/prepare_ada_online.py C:\build\official-v4
Push-Location C:\build\official-v4\zk-pow
cargo test --locked --release --example pearl_ada_online
cargo test --locked --release --lib pipeline_verifier_tests
cargo build --locked --release --example pearl_ada_online
Pop-Location
```

Use `target\release\examples\pearl_ada_online.exe` as `Pearl-Ada.exe`.
The distribution lifts the unchanged device files from verified V1 or V1.1:

| File | Required SHA-256 |
|---|---|
| `fp8-engine.exe` | `475981e2931aca9d521fae7a2dd0d56870b0240ff6b78a30491af59fc0f00fdb` |
| `fp8-payload.dll` | `3e769f6ebe71ebce2c025adeea03e4fa47c4c586d073580ab626ca3d1ed803d1` |

No CUDA rebuild; never put V62 or a candidate DLL into this test. Record the
new EXE and both frozen SHA-256 values and both source pins in the manifest.
Check `Pearl-Ada.exe --version`, `--help`, and `fp8-engine.exe --payload-info`
without a device job or a live pool connection. Original 1.1 remains separate.

## Real-device acceptance

The old arguments and default endpoint are unchanged. The test version
defaults to bounded pipeline mode; additionally pass `--serial` to run the
synchronous MODE18 control. Use the same device, wallet configuration, epoch
when feasible and comparable warm conditions; use A/B/B/A launch order.
Entry and every measured arm must report V60/MODE18 and the original 16-sample
admission. Compare repeated warmed credited windows rather than startup.
Save the normal auto-generated diagnostic logs. Do not log keys, raw operands,
proof bytes, passwords or wallets. Retain the one-second console, GPU sensors
and exit summary.

The two post-admission official sample strips/tickets remain individually
verified. Every result binds the original authenticated effective target,
job/header, session epoch and monotonic sequence; only the network owner
submits/counters after a fresh complete-frame drain. Up to two leases can
exist, including pending results. No out-of-order retire or duplicate
credit. A dropped GPU job is released with D only after F and before B; a
successful B already retired the engine's lease. Verified B uses immutable
parent/seed/allocation identity. Leave the original 30-second per-command
GPU watchdog and original proof/share/ACK handling intact. No credit for
incomplete, stale, timed-out, rejected proof or failed sample work.

`ADA_PIPELINE_GROUP`: interval intersection in a shared **host** monotonic
clock (other group CPU prepare/verification versus current scan including
the host receipt), not CUDA-only overlap or a speed claim. `ADA_GROUP` remains
credited only. `ADA_LIVE` records end-to-end valid groups and share outcomes.
No GPU or pool performance is inferred from local tests.
