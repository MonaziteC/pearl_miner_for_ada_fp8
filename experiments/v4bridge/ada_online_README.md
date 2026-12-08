# Pearl Ada Online 1.1 for Windows

For NVIDIA Ada GPUs (compute capability **8.9**). Extract all three binaries to one directory. CUDA 12.8-compatible NVIDIA drivers are required; the package already contains the CUDA payload and does not require the CUDA Toolkit or Python. This version keeps the V60 payload ABI and the previously validated MODE18 mining kernel unchanged.

PowerShell:
    
    $env:PEARL_WALLET = 'YOUR_PRL_TESTNET_ADDRESS'
    .\Pearl-Ada.exe --worker Ada4070 --seconds 120

Remove --seconds to run continuously; Ctrl+C stops a console run. --gpu sets the CUDA ordinal (default 0). --pool HOST:PORT overrides prl-test.suprnova.cc:3390 with another compatible explicit V4 testnet endpoint. The tested V75-compatible RPC is plaintext TCP; do not put a reusable secret in the password. The pool defaults to pass=x. Set PEARL_POOL_PASS only if that pool requires a separate password. Never publish your wallet, credentials or raw proof frames in reports.

Online startup authorizes, validates the certificate version and authenticated chain of the real job, checks 16 independently computed official samples, and compares the MODE18 kernel with MODE4 at all 32,000 tile digests and complete hit sets, including digest-disabled hit decisions. Admission work receives no credit and is not submitted. There is no CPU/INT7 or other device fallback. Each production group repeats two official strip/ticket checks; each submitted share is independently checked and verified again after canonical proof round-trip, and current job and difficulty are rechecked before submission. Unsupported or ambiguous difficulty invalidates work until a fresh authenticated notification. Transport loss reconnects to the configured endpoint with capped backoff and fresh real-job qualification. Network ACK timeout is unknown, never a rejected or accepted share, and the proof is never replayed. Use an ASCII TEMP path if the packaged C++ engine cannot handle the Windows profile path.

Detailed diagnostics are saved automatically. The terminal prints the log path once, then one new status line about once per second. Status uses completed, non-stale online work in that time window, not CUDA kernel peak. GPU board power and temperature come from the matching physical NVML device on an independent one-second sampling thread; unavailable readings or samples older than three seconds appear as --. The timestamped log is under %LOCALAPPDATA%\Pearl-Ada\logs by default. Set PEARL_LOG_DIR to override it. You do not need Tee-Object. Ctrl+C requests a normal stop and writes a final summary; forcibly killing the process can lose buffered tail lines. The log reports any finite queue overflow instead of silently hiding it.

In the saved log read [ADA_ADMISSION], [ADA_GROUP], [ADA_LIVE], and [ADA_SHARE]. Report accepted shares only if an actual accepted ACK is logged. [SCAN_QUEUE28] is CUDA-scoped, not online throughput. Share submission is paced at one per 2 seconds as in the V75 path; eligible hits during the pacing interval are reported separately. Stale/admission work is not credited. CI compiles and validates distribution metadata only; it does not contact a pool, run CUDA arithmetic or report accepted shares.

All processing is on the local machine and only starts on deliberate invocation with the user's own wallet. The package does not install a service, auto-start or run in the background.

## DLL-only updates

Keep Pearl-Ada.exe and fp8-engine.exe once the first live release is qualified. Close both before replacing the single fp8-payload.dll beside them. Use only a matching published Windows x64 payload and verify SHA256. The adapter loads that exact adjacent DLL, requires C ABI 1, and logs its actual version. The miner additionally requires resident pipe v1, SM89, the committed geometry, and real-job admission capabilities before it authorizes. [ADA_BACKEND] reports the mode that actually passed; it must not change mid-session. An older benchmark DLL or different geometry does not silently work; a changed pipe, proof protocol or geometry requires a separate host release.
