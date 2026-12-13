<!-- szl:header v1 -->
[![org: szl-holdings](https://img.shields.io/badge/org-szl--holdings-black)](https://github.com/szl-holdings)
[![doctrine](https://img.shields.io/badge/doctrine-control%20before%20action%20%C2%B7%20evidence%20after-blue)](https://a-11-oy.com)
[![hf](https://img.shields.io/badge/HF-SZLHOLDINGS%2FChaskaLLM-yellow)](https://huggingface.co/SZLHOLDINGS/ChaskaLLM)

**Control before action. Evidence after.**

Part of the [szl-holdings](https://github.com/szl-holdings) estate ·
Product: [a-11-oy.com](https://a-11-oy.com) ·
Proof: [a11oy.net](https://a11oy.net)
<!-- /szl:header -->

# ChaskaLLM

**Efficient CPU inference mouth for Soft Shield / edge agent stacks.**

**Face:** Stephen Lutar — CTO, SZL Holdings Inc  
**Hub weights:** [SZLHOLDINGS/ChaskaLLM](https://huggingface.co/SZLHOLDINGS/ChaskaLLM)  
**Try:** [chaskaclaw.com/chat](https://www.chaskaclaw.com/chat/)  
**Status:** Packaging + serving source in GitHub · GGUF weights on Hugging Face · **feature expansion deferred** per owner priority reset

## Scope and data boundary

The README excerpt does not establish that ChaskaLLM is not a clinical tool. Clinical use, patient data, PHI, and synthetic-only data requirements are UNKNOWN. Packaging and serving source are in GitHub; large GGUF weights are on Hugging Face and are not stored in Git.

## What this repo is

| Path | Role |
|------|------|
| `ops/chaskallm_api.py` | House GPU-less chat API (llama.cpp CPU, uploads, API keys) |
| `smoke/` | Honest smoke scope notes + mirrored receipt |
| `NOTICE` | Packaging Apache-2.0 vs upstream Qwen weight license reconciliation |
| Hugging Face GGUF | Large weights — **not** stored in Git |

## What this repo is not

- Not a from-scratch SZL base train receipt
- Not ChaskaClaw (OpenShell twin) and not NVIDIA NemoClaw
- Not an investor-complete product by itself (Stephen: repo + chat endpoint alone ≠ meeting demo)

## Model details

- Default base: `Qwen/Qwen3-4B-Instruct-2507` (`4b` lane, `chaskallm-4b.Q4_K_M.gguf` on Hugging Face)
- Retired base: `Qwen/Qwen2.5-3B-Instruct` (`3b` legacy lane; removed from Hugging Face main but still in its git history; chaskaclaw.com serves it until the 4B deploy)
- Quant: Q4_K_M GGUF (4B Soft Shield default)
- Runtime: llama.cpp `-ngl 0` (CPU)
- Naming lock: **ChaskaLLM** = mouth · **ChaskaClaw** = house OpenShell twin

Caller prompts use llama.cpp's binary prompt-file option. See
[the prompt transport contract and deployment compatibility requirements](docs/CLI-PROMPT-TRANSPORT.md).

## What this is NOT

- Not a from-scratch SZL base train receipt.
- Not ChaskaClaw (the OpenShell twin) and not NVIDIA NemoClaw.
- Not an investor-complete product by itself; the repository and chat endpoint alone are not a meeting demo.
- Not cryptographic verification: `/v1/tokenless/prove` compares string markers, does not rerun the loop, and does not authenticate artifact authorship.
- Not a full passing smoke receipt for the retired 3B build: `smoke/SMOKE-HQ-LATEST.json` has a false `pass` result, and its public PASS badge covered only the 3B lane.
- Not under current feature expansion: further Chaska feature and card expansion is deferred by owner decision.

## License

Code and weights are licensed separately, as `NOTICE` explains:

- **This repository’s code:** Apache-2.0 (`LICENSE`)
- **Upstream weights:** redistributed weights carry their upstream license; packaging Apache-2.0 does not re-license them
  - `chaskallm-4b.Q4_K_M.gguf`: upstream `Qwen/Qwen3-4B-Instruct-2507` and `unsloth/Qwen3-4B-Instruct-2507-GGUF` both declare `license: apache-2.0` on the Hub
  - `chaskallm-3b.Q4_K_M.gguf` (retired): upstream `Qwen/Qwen2.5-3B-Instruct` declares `license: other` / `license_name: qwen-research` on the Hub; Qwen research / upstream notices apply to it

This section reports upstream Hub metadata. It is not a legal determination.

## Smoke honesty

See `smoke/SMOKE-SCOPE.md`.

- **4B lane:** `smoke/SMOKE-4B-LATEST.json` (mirrored from Hugging Face), 7 / 7 checks passed on 2026-10-28.
- **Retired 3B build:** `smoke/SMOKE-HQ-LATEST.json` ends with `"pass": false`, because its internal 1.1B lane (`chat_fast_1b`) failed. Its public PASS badge covered the 3B lane only (`publication_badge: PASS_3B_ONLY`, `full_receipt_pass: false` in `smoke/SCOPE.json`). The failed case is preserved.

## Tokenless status scope

`/v1/tokenless/prove` reports local artifact presence, marker equality, and the
scoreboard's reported status. The fields named `signatures` and `*_sig` contain
or compare string markers; they do not perform cryptographic verification.
A missing or mismatched P3 marker fails its check. A `RESULT.md` file cannot
turn a failed or unavailable scoreboard result into success.

The existing scoreboard contract accepts `passed: 24` with `loops: 24`, or the
legacy explicit boolean `ok: true`. The latter is aggregate reported evidence,
not an independently counted 24-loop witness. The endpoint does not rerun the
loop or authenticate artifact authorship. Its returned `ok` reflects these
local checks; writing the status files remains best effort and is not a durable
publication acknowledgment. Historical smoke captures are not regenerated by
this source repair.

## Priority note (2026-10-26)

Further Chaska feature and card expansion is deferred by owner decision. Critical path: A11oy, Killinchu, existing SZL models. This repo closes the **GitHub source gap** for ChaskaLLM while keeping it in the deferred column for feature work.
