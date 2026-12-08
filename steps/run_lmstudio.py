#!/usr/bin/env python3
"""LM Studio runner for Lab 22 (Tasks 1-4), producing verify.py-compatible results/*.json and *.svg.

Uses Python stdlib + servekit + lms CLI + LM Studio OpenAI-compatible HTTP API (http://127.0.0.1:1234).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from _common import ROOT, SUBMISSION, save, stamp, table

from servekit import kv, svgplot
from servekit.client import Result, _read_body_chunks
from servekit.load import knee, run_open_loop, summarize
from servekit.prompts import gate_correct, load_jsonl, load_prompt, turn_prompt

LMS_URL = "http://127.0.0.1:1234"
LOG_DIR = Path.home() / ".lmstudio" / "server-logs"
LMS_MODELS_DIR = Path.home() / ".lmstudio" / "models"
GATE_KEYS = ("max_mean_kld", "min_same_top_pct", "max_vi_drop_pts")


def latest_log_file() -> Path | None:
    if not LOG_DIR.exists():
        return None
    logs = sorted(LOG_DIR.rglob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    return logs[0] if logs else None


def log_size() -> tuple[Path | None, int]:
    p = latest_log_file()
    return (p, p.stat().st_size) if p else (None, 0)


def read_log_delta(path: Path | None, offset: int) -> str:
    if not path or not path.exists():
        return ""
    with path.open("rb") as f:
        f.seek(min(offset, path.stat().st_size))
        return f.read().decode("utf-8", errors="replace")


def api_get(path: str) -> dict:
    with urllib.request.urlopen(f"{LMS_URL}{path}", timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def api_post(path: str, payload: dict, timeout: float = 120.0) -> dict:
    req = urllib.request.Request(
        f"{LMS_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def lms_load(model_key: str, ctx: int, parallel: int, wait_s: float = 120.0) -> None:
    """Unload all models and load model_key with exact -c and --parallel via lms CLI."""
    subprocess.run(["lms", "unload", "--all"], capture_output=True, text=True, timeout=30)
    time.sleep(1.0)
    cmd = ["lms", "load", model_key, "-c", str(ctx), "--parallel", str(parallel), "-y"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0:
        raise RuntimeError(f"lms load failed ({res.returncode}): {res.stderr or res.stdout}")
    deadline = time.time() + wait_s
    while time.time() < deadline:
        try:
            models = api_get("/api/v0/models").get("data", [])
            for m in models:
                if m.get("id") == model_key and m.get("state") == "loaded":
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for {model_key} to be loaded")


async def lms_complete(url: str, payload: dict, timeout: float = 300.0) -> Result:
    """Async SSE streaming client for LM Studio /v1/completions, returning servekit.client.Result."""
    u = urlparse(url)
    host, port = u.hostname or "127.0.0.1", u.port or 1234
    body = json.dumps({**payload, "stream": True, "stream_options": {"include_usage": True}}).encode("utf-8")
    req = (
        f"POST /v1/completions HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\n"
        f"Accept: text/event-stream\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
    ).encode("utf-8") + body
    r = Result()
    writer = None
    try:
        async with asyncio.timeout(timeout):
            reader, writer = await asyncio.open_connection(host, port)
            r.sent = time.perf_counter()
            writer.write(req)
            await writer.drain()

            status_line = await reader.readline()
            parts = status_line.decode("latin1").split()
            status = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
            chunked = False
            while True:
                h = await reader.readline()
                if h in (b"\r\n", b"\n", b""):
                    break
                if h.lower().startswith(b"transfer-encoding:") and b"chunked" in h.lower():
                    chunked = True
            if status != 200:
                err_body = b""
                async for ch in _read_body_chunks(reader, chunked):
                    err_body += ch
                r.error = f"HTTP {status}: {err_body.decode('utf-8', 'replace')[:200]}"
                return r

            buf, last, chunks = b"", None, []
            usage = {}
            async for raw in _read_body_chunks(reader, chunked):
                buf += raw
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    s = line.decode("utf-8", "replace").strip()
                    if not s.startswith("data:"):
                        continue
                    data_s = s[5:].strip()
                    if data_s == "[DONE]":
                        break
                    try:
                        ev = json.loads(data_s)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("usage"):
                        usage = ev["usage"]
                    choices = ev.get("choices") or []
                    if choices:
                        txt = choices[0].get("text") or ""
                        if txt:
                            now = time.perf_counter()
                            if r.ttft is None:
                                r.ttft = now - r.sent
                            elif last is not None:
                                r.itl.append(now - last)
                            last = now
                            chunks.append(txt)
                            r.n_out += 1
            r.e2e = time.perf_counter() - r.sent
            r.text = "".join(chunks)
            if usage:
                r.timings = {
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                }
                if usage.get("completion_tokens"):
                    r.n_out = usage["completion_tokens"]
            r.ok = r.ttft is not None
            if not r.ok and not r.error:
                r.error = "empty stream (no tokens received)"
    except TimeoutError:
        r.error = f"timeout > {timeout}s"
    except Exception as e:
        r.error = f"{type(e).__name__}: {e}"
    finally:
        if writer is not None:
            writer.close()
    return r


def lms_complete_sync(url: str, payload: dict, timeout: float = 300.0) -> Result:
    return asyncio.run(lms_complete(url, payload, timeout))


def parse_gemma4_kv_from_log(log_text: str) -> dict:
    """Parse llama_kv_cache_iswa non-SWA + SWA buffers from LM Studio debug log."""
    non_swa = re.findall(
        r"llama_kv_cache:\s+size\s*=\s*([\d.]+)\s*MiB\s*\(\s*(\d+)\s*cells,\s*(\d+)\s*layers.*?K \((\w+)\):\s*([\d.]+)\s*MiB,\s*V \((\w+)\):\s*([\d.]+)\s*MiB",
        log_text,
    )
    # In Gemma 4 ISWA, non-SWA is printed first (3 layers, full ctx) and SWA second (12 layers, 2560 cells)
    parsed = []
    for m in non_swa[-2:]:
        parsed.append({
            "total_mib": float(m[0]),
            "cells": int(m[1]),
            "layers": int(m[2]),
            "k_type": m[3],
            "k_mib": float(m[4]),
            "v_type": m[5],
            "v_mib": float(m[6]),
        })
    return {"entries": parsed, "total_mib": round(sum(e["total_mib"] for e in parsed), 2)} if parsed else {}


def parse_prompt_timing_from_log(log_text: str) -> dict:
    """Extract prompt eval count & cache hit (n_past) from the latest slot update_slots / print_timing block."""
    # Look for 'n_past = X' or 'prompt eval time = ... / Y tokens'
    eval_m = re.findall(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens", log_text)
    tok_m = re.findall(r"tokens:\s*text\s*=\s*(\d+),\s*total\s*=\s*(\d+)", log_text)
    npast_m = re.findall(r"n_past\s*=\s*(\d+)", log_text)
    swa_reset = "forcing full prompt re-processing" in log_text
    prompt_eval_n = int(eval_m[-1][1]) if eval_m else None
    prompt_eval_ms = float(eval_m[-1][0]) if eval_m else None
    total_tok = int(tok_m[-1][0]) if tok_m else None
    cache_n = (total_tok - prompt_eval_n) if (total_tok is not None and prompt_eval_n is not None) else None
    if cache_n is not None and cache_n < 0:
        cache_n = 0
    return {
        "prompt_n": prompt_eval_n,
        "prompt_ms": prompt_eval_ms,
        "total_tokens": total_tok,
        "cache_n": cache_n,
        "n_past_log": int(npast_m[-1]) if npast_m else None,
        "swa_forced_reprocess": swa_reset,
    }


# ---------------------------------------------------------------------------
# TASK 1: KV Calculator
# ---------------------------------------------------------------------------
def run_task1() -> dict:
    print("\n=== TASK 1 · KV CALCULATOR ===")
    configs = sorted((ROOT / "data" / "configs").glob("*.json"))
    calc_rows = []
    for c in configs:
        cfg = kv.load_config(c)
        s = kv.attention_shape(cfg)
        bpt = kv.kv_bytes_per_token(cfg, "f16")
        calc_rows.append({
            "config": c.name,
            **s,
            "bytes_per_token_f16": bpt,
            "kib_per_token_f16": bpt / 1024,
            "mib_at_4096_f16": kv.kv_mib(cfg, 4096, "f16"),
            "mib_at_32768_f16": kv.kv_mib(cfg, 32768, "f16"),
        })

    # Also document Gemma 4 E2B hybrid ISWA + shared KV architecture (refused by standard formula)
    # From GGUF metadata: 35 blocks, 20 shared_kv_layers -> 15 active KV layers (3 full + 12 SWA),
    # kv_heads=1, non-SWA head_dim=512, SWA head_dim=256 (sliding_window=512).
    # Standard formula refuses hybrid/SWA; exact ISWA calculation uses separate full + SWA buffers.
    gemma4_note = {
        "config": "gemma-4-E2B (hybrid ISWA + shared KV)",
        "layers_total": 35,
        "shared_kv_layers": 20,
        "kv_layers_full": 3,
        "kv_layers_swa": 12,
        "kv_heads": 1,
        "head_dim_full": 512,
        "head_dim_swa": 256,
        "skipped": "hybrid ISWA (3 full + 12 SWA + 20 shared KV layers): cannot use uniform 2*L*H_kv*D formula; computed per-buffer",
    }
    calc_rows.append(gemma4_note)

    print(table(
        [[r["config"], r.get("layers", r.get("layers_total")), r.get("kv_heads"),
          r.get("head_dim", f"{r.get('head_dim_full')}/{r.get('head_dim_swa')}"),
          int(r["bytes_per_token_f16"]) if r.get("bytes_per_token_f16") else None,
          f"{r['mib_at_4096_f16']:.1f}" if r.get("mib_at_4096_f16") else None,
          r.get("skipped", "")] for r in calc_rows],
        ["config", "layers", "kv_heads", "head_dim", "B/tok(f16)", "MiB@4k", "note"],
    ))

    # Check live LM Studio server allocations at ctx=131072 (from existing log) and ctx=8192 (fresh reload)
    checks = []
    # 1) Fresh reload at ctx=8192, parallel=1
    log_p, off = log_size()
    lms_load("google/gemma-4-e2b", ctx=8192, parallel=1)
    delta = read_log_delta(log_p, off)
    parsed_8k = parse_gemma4_kv_from_log(delta)
    if parsed_8k and len(parsed_8k["entries"]) == 2:
        full_e, swa_e = parsed_8k["entries"][0], parsed_8k["entries"][1]
        c_full = 2 * full_e["layers"] * 1 * 512 * kv.CACHE_TYPE_BYTES[full_e["k_type"]] * full_e["cells"] / 2**20
        c_swa = 2 * swa_e["layers"] * 1 * 256 * kv.CACHE_TYPE_BYTES[swa_e["k_type"]] * swa_e["cells"] / 2**20
        calc_total = c_full + c_swa
        got_total = parsed_8k["total_mib"]
        diff_pct = (got_total - calc_total) / calc_total * 100
        checks.append({
            "model": "gemma-4-E2B-it-Q4_K_M.gguf",
            "config": "gemma-4-E2B (ISWA)",
            "cache_type": f"{full_e['k_type']}/{full_e['v_type']}",
            "ctx": 8192,
            "parallel": 1,
            "full_attn": {"layers": full_e["layers"], "cells": full_e["cells"], "calc_mib": round(c_full, 2), "server_mib": full_e["total_mib"]},
            "swa_attn": {"layers": swa_e["layers"], "cells": swa_e["cells"], "calc_mib": round(c_swa, 2), "server_mib": swa_e["total_mib"]},
            "calc_mib": round(calc_total, 2),
            "server_mib": round(got_total, 2),
            "diff_pct": round(diff_pct, 2),
        })
        print(f"ctx=8192 (np=1): calc {calc_total:.2f} MiB · server {got_total:.2f} MiB · diff {diff_pct:+.2f}%")

    # 2) Also check ctx=131072, parallel=4 from earlier load in log
    if log_p and log_p.exists():
        full_log = log_p.read_text(encoding="utf-8", errors="replace")
        m_131k = re.findall(
            r"llama_kv_cache:\s+size\s*=\s*([\d.]+)\s*MiB\s*\(\s*(131072|2560)\s*cells,\s*(\d+)\s*layers.*?K \((\w+)\):\s*([\d.]+)\s*MiB,\s*V \((\w+)\):\s*([\d.]+)\s*MiB",
            full_log,
        )
        if len(m_131k) >= 2:
            f_m = next((x for x in m_131k if x[1] == "131072"), None)
            s_m = next((x for x in m_131k if x[1] == "2560"), None)
            if f_m and s_m:
                c_full = 2 * int(f_m[2]) * 1 * 512 * kv.CACHE_TYPE_BYTES[f_m[3]] * int(f_m[1]) / 2**20
                c_swa = 2 * int(s_m[2]) * 1 * 256 * kv.CACHE_TYPE_BYTES[s_m[3]] * int(s_m[1]) / 2**20
                calc_total = c_full + c_swa
                got_total = float(f_m[0]) + float(s_m[0])
                diff_pct = (got_total - calc_total) / calc_total * 100
                checks.append({
                    "model": "gemma-4-E2B-it-Q4_K_M.gguf",
                    "config": "gemma-4-E2B (ISWA)",
                    "cache_type": f"{f_m[3]}/{f_m[5]}",
                    "ctx": 131072,
                    "parallel": 4,
                    "full_attn": {"layers": int(f_m[2]), "cells": int(f_m[1]), "calc_mib": round(c_full, 2), "server_mib": float(f_m[0])},
                    "swa_attn": {"layers": int(s_m[2]), "cells": int(s_m[1]), "calc_mib": round(c_swa, 2), "server_mib": float(s_m[0])},
                    "calc_mib": round(calc_total, 2),
                    "server_mib": round(got_total, 2),
                    "diff_pct": round(diff_pct, 2),
                })
                print(f"ctx=131072 (np=4): calc {calc_total:.2f} MiB · server {got_total:.2f} MiB · diff {diff_pct:+.2f}%")

    data = stamp("LM Studio (llama.cpp-win-x86_64-vulkan-avx2 2.14.0)", ctx=4096, calc=calc_rows, server_checks=checks)
    save("kv.json", data)
    return data


# ---------------------------------------------------------------------------
# TASK 2: Prompt Order
# ---------------------------------------------------------------------------
def run_task2(turns: int = 20) -> dict:
    print(f"\n=== TASK 2 · PROMPT ORDER ({turns} turns per layout) ===")
    lms_load("google/gemma-4-e2b", ctx=8192, parallel=1)
    qs = load_jsonl("questions.jsonl")
    runs = []
    for layout in ("A", "B"):
        print(f"… Layout {layout}: {turns} turns (+1 warm-up)")
        rows = []
        for t in range(-1, turns):
            q = qs[(t + 1) % len(qs)]["text"]
            prompt = turn_prompt(layout, t + 1, q)
            log_p, off = log_size()
            r = lms_complete_sync(
                LMS_URL,
                {"model": "google/gemma-4-e2b", "prompt": prompt, "max_tokens": 8, "temperature": 0, "seed": 0},
                timeout=120.0,
            )
            if not r.ok:
                raise RuntimeError(f"Layout {layout} turn {t} failed: {r.error}")
            delta = read_log_delta(log_p, off)
            lt = parse_prompt_timing_from_log(delta)
            row = r.row()
            row["prompt_n"] = lt["prompt_n"] if lt["prompt_n"] is not None else r.timings.get("prompt_tokens")
            row["cache_n"] = lt["cache_n"]
            row["prompt_ms"] = lt["prompt_ms"]
            row["swa_forced_reprocess"] = lt["swa_forced_reprocess"]
            if t >= 0:
                rows.append({"turn": t, **row})
                if t in (0, turns - 1):
                    print(f"  turn {t:2d}: TTFT={r.ttft*1000:7.1f} ms | prompt_n={row['prompt_n']} | cache_n={row['cache_n']}")
        ttft = [x["ttft_s"] for x in rows]
        runs.append({
            "variant": f"{layout}·LMStudio",
            "layout": layout,
            "cache_reuse": 0,
            "turns": rows,
            "ttft_median_s": statistics.median(ttft),
            "ttft_mean_s": statistics.fmean(ttft),
            "prompt_n_median": statistics.median(x["prompt_n"] or 0 for x in rows),
            "cache_n_median": statistics.median(x["cache_n"] or 0 for x in rows),
        })

    print(table(
        [[r["variant"], f"{r['ttft_median_s']*1000:.0f}", int(r["prompt_n_median"]), int(r["cache_n_median"])] for r in runs],
        ["biến thể", "TTFT trung vị (ms)", "prompt_n trung vị", "cache_n trung vị"],
    ))
    svgplot.lines(
        ROOT / "results" / "prompt_order.svg",
        [{"name": r["variant"], "pts": [(x["turn"] + 1, x["ttft_s"] * 1000) for x in r["turns"]]} for r in runs],
        title="TTFT theo lượt: Layout A (prefix cố định) vs B (giờ ở đầu)",
        xlabel="lượt",
        ylabel="TTFT (ms)",
    )
    data = stamp(
        "LM Studio (llama.cpp-win-x86_64-vulkan-avx2 2.14.0)",
        model="gemma-4-E2B-it-Q4_K_M.gguf",
        n_predict=8,
        runs=runs,
    )
    save("prompt_order.json", data)
    return data


# ---------------------------------------------------------------------------
# TASK 3: Quant/Model Ladder + Gate
# ---------------------------------------------------------------------------
def read_gate() -> dict:
    p = SUBMISSION / "gate.json"
    if not p.exists():
        raise SystemExit("Thiếu submission/gate.json")
    g = json.loads(p.read_text(encoding="utf-8"))
    missing = [k for k in GATE_KEYS if g.get(k) is None]
    if missing:
        raise SystemExit(f"gate.json thiếu: {missing}")
    g["file_edited"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(p.stat().st_mtime))
    return g


def bench_lms(model_key: str, repeats: int = 5) -> dict:
    # ~512-token prompt built from deterministic text; each repeat has a unique prefix so prefix cache doesn't skew prefill
    base_sentence = "Kho HN1 ghi nhận 12 kiện hàng điện tử, 8 kiện hàng may mặc và 5 kiện hàng y tế cần chuyển tuyến chiều nay. "
    pp_body = (base_sentence * 18) + "\nTóm tắt số lượng bằng một từ:"

    # Warm-up
    lms_complete_sync(LMS_URL, {"model": model_key, "prompt": f"Khởi động: {pp_body}", "max_tokens": 4, "temperature": 0}, timeout=60)

    pp_rates, tg_rates = [], []
    for i in range(repeats):
        # Prefill measurement (unique prefix per repeat to bypass prefix cache)
        pp_prompt = f"Lần đo #{i + 100}: {pp_body}"
        log_p, off = log_size()
        r_pp = lms_complete_sync(LMS_URL, {"model": model_key, "prompt": pp_prompt, "max_tokens": 4, "temperature": 0}, timeout=60)
        lt = parse_prompt_timing_from_log(read_log_delta(log_p, off))
        ptok = lt["prompt_n"] or 500
        if r_pp.ok and r_pp.ttft and r_pp.ttft > 0:
            pp_rates.append(ptok / r_pp.ttft)

        # Decode measurement (128 tokens)
        tg_prompt = f"Lần #{i + 100}: Hãy đếm từ 1 đến 200, mỗi số cách nhau một dấu phẩy, không giải thích:\n1, 2, 3,"
        r_tg = lms_complete_sync(LMS_URL, {"model": model_key, "prompt": tg_prompt, "max_tokens": 128, "temperature": 0}, timeout=120)
        if r_tg.ok and r_tg.itl:
            decode_s = sum(r_tg.itl)
            gen_toks = max(len(r_tg.itl), 1)
            tg_rates.append(gen_toks / decode_s)

    return {
        "pp512_tok_s": statistics.fmean(pp_rates),
        "pp512_std": statistics.stdev(pp_rates) if len(pp_rates) > 1 else 0.0,
        "tg128_tok_s": statistics.fmean(tg_rates),
        "tg128_std": statistics.stdev(tg_rates) if len(tg_rates) > 1 else 0.0,
        "tg128_samples": [round(x, 2) for x in tg_rates],
        "repeats": repeats,
    }


def vi_score_lms(model_key: str) -> dict:
    tasks = load_jsonl("vi_tasks.jsonl")
    rows = []
    for t in tasks:
        prompt = (
            "Bạn là trợ lý vận hành. Trả lời bằng tiếng Việt, chỉ ghi đáp án trên một dòng, không giải thích.\n\n"
            f"{t['note']}\n\n{t['question']}\nĐáp án:"
        )
        r = lms_complete_sync(
            LMS_URL,
            {"model": model_key, "prompt": prompt, "max_tokens": 24, "temperature": 0, "seed": 0, "stop": ["\n", "<end_of_turn>", "<turn|>"]},
            timeout=60.0,
        )
        ok = bool(r.ok and gate_correct(t, r.text))
        rows.append({
            "id": t["id"],
            "kind": t["kind"],
            "ok": ok,
            "answer": t["answer"],
            "output": r.text.strip()[:80],
            "error": r.error,
        })
    n_ok = sum(x["ok"] for x in rows)
    return {"n": len(rows), "correct": n_ok, "score_pct": 100 * n_ok / len(rows), "items": rows}


def run_task3(repeats: int = 5) -> dict:
    print("\n=== TASK 3 · MODEL/QUANT LADDER + GATE ===")
    gate = read_gate()
    candidates = [
        {
            "model_key": "google/gemma-4-e2b",
            "file": "gemma-4-E2B-it-Q4_K_M.gguf",
            "gguf": LMS_MODELS_DIR / "lmstudio-community" / "gemma-4-E2B-it-GGUF" / "gemma-4-E2B-it-Q4_K_M.gguf",
        },
        {
            "model_key": "gemma-4-e4b-it",
            "file": "gemma-4-E4B-it-UD-Q4_K_XL.gguf",
            "gguf": LMS_MODELS_DIR / "unsloth" / "gemma-4-E4B-it-GGUF" / "gemma-4-E4B-it-UD-Q4_K_XL.gguf",
        },
    ]

    rows = []
    for c in candidates:
        print(f"… Loading {c['model_key']} ({c['file']})")
        lms_load(c["model_key"], ctx=8192, parallel=1)
        print(f"… Benchmarking speed ×{repeats}")
        b = bench_lms(c["model_key"], repeats=repeats)
        print(f"  pp~512: {b['pp512_tok_s']:.1f}±{b['pp512_std']:.1f} t/s | tg128: {b['tg128_tok_s']:.1f}±{b['tg128_std']:.1f} t/s")
        print("… Running 30 Vietnamese LogiX tasks")
        v = vi_score_lms(c["model_key"])
        print(f"  VN score: {v['correct']}/{v['n']} ({v['score_pct']:.1f}%)")
        rows.append({
            "model": c["file"],
            "model_key": c["model_key"],
            "size_gib": c["gguf"].stat().st_size / 2**30,
            **b,
            "kld": {
                "mean_kld": None,
                "same_top_pct": None,
                "note": "Không đo được qua LM Studio API (thiếu llama-perplexity và base logits 16-bit cho Gemma 4).",
            },
            "vi": v,
        })

    ref = max(rows, key=lambda r: r["size_gib"])
    for r in rows:
        drop = ref["vi"]["score_pct"] - r["vi"]["score_pct"]
        doors = {
            "door1_kld": None,  # cannot measure via LM Studio HTTP API
            "door2_long_context": None,
            "door3_vi_tasks": drop <= gate["max_vi_drop_pts"],
        }
        note = (
            "Qua cửa 3 (tiếng Việt), chưa đủ điều kiện kết luận qua toàn bộ gate vì thiếu cửa 1 (KLD)."
            if doors["door3_vi_tasks"]
            else f"TRƯỢT cửa 3 (tụt {drop:.1f} điểm % > ngưỡng {gate['max_vi_drop_pts']}), thiếu cửa 1 (KLD)."
        )
        r["gate"] = {
            "vi_drop_pts_vs_ref": round(drop, 2),
            "reference": ref["model"],
            **doors,
            "pass": False,  # Door 1 KLD missing; cannot declare full pass
            "note": note,
        }

    print(table(
        [[r["model"], f"{r['size_gib']:.2f}", f"{r['tg128_tok_s']:.1f}±{r['tg128_std']:.1f}",
          f"{r['pp512_tok_s']:.0f}", "N/A", f"{r['vi']['correct']}/{r['vi']['n']}",
          "Cửa 3 QUA (thiếu KLD)" if r["gate"]["door3_vi_tasks"] else "TRƯỢT cửa 3"] for r in rows],
        ["model", "GiB", "tg t/s", "pp t/s", "KLD", "VN", "gate"],
    ))
    names = [r["model"].replace(".gguf", "") for r in rows]
    svgplot.bars(
        ROOT / "results" / "quant.svg",
        names,
        [
            {"name": "tg128 t/s", "vals": [r["tg128_tok_s"] for r in rows]},
            {"name": "điểm VN %", "vals": [r["vi"]["score_pct"] for r in rows]},
        ],
        title="So sánh model/quant trên LM Studio: tốc độ decode & điểm tiếng Việt",
        ylabel="",
    )
    data = stamp(
        "LM Studio (llama.cpp-win-x86_64-vulkan-avx2 2.14.0)",
        gate_thresholds=gate,
        kld_base=None,
        rows=rows,
    )
    save("quant.json", data)
    return data


# ---------------------------------------------------------------------------
# TASK 4: Open-loop Load Sweep
# ---------------------------------------------------------------------------
def make_payload_fn(model_key: str, n_predict: int):
    def make(i: int) -> dict:
        return {
            "model": model_key,
            "prompt": load_prompt(i),
            "max_tokens": n_predict,
            "temperature": 0.7,
            "seed": i,
        }
    return make


async def sweep_warm_up(url: str, make, np_: int) -> list[Result]:
    out = []
    for rnd in range(2):
        out += await asyncio.gather(*(lms_complete(url, make(10_000 + rnd * 100 + k), 600) for k in range(np_)))
    return out


async def run_lms_open_loop(url: str, make_payload, rate: float, n: int, seed: int, burstiness: float, timeout: float):
    from servekit.load import arrivals
    offs = arrivals(rate, n, seed, burstiness)
    t0 = time.perf_counter()

    async def one(i: int, at: float) -> Result:
        delay = t0 + at - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        return await lms_complete(url, make_payload(i), timeout)

    results = await asyncio.gather(*(one(i, at) for i, at in enumerate(offs)))
    return list(results), time.perf_counter() - t0


def run_task4(nps: list[int] | None = None, n_req: int = 16, n_predict: int = 32) -> dict:
    print("\n=== TASK 4 · OPEN-LOOP SWEEP ===")
    nps = nps or [1, 2]
    model_key = "google/gemma-4-e2b"
    slo_ttft, slo_itl = 2.0, 0.1
    stop_factor = 2.5
    timeout = 30.0
    seed = 22
    make = make_payload_fn(model_key, n_predict)

    rates = [0.12, 0.20, 0.32, 0.48]
    curves = []
    for np_ in nps:
        ctx = 4096 * np_
        print(f"… Loading {model_key} with --parallel {np_} (-c {ctx})")
        lms_load(model_key, ctx=ctx, parallel=np_)
        warm = asyncio.run(sweep_warm_up(LMS_URL, make, np_))
        alone = lms_complete_sync(LMS_URL, make(19_999), timeout=120.0)
        if not alone.ok or not all(w.ok for w in warm):
            raise RuntimeError(f"Warm-up failed for np={np_}: {[w.error for w in warm + [alone] if not w.ok][:2]}")
        print(f"-np {np_}: warm-up {len(warm)} req, 1 req một mình: TTFT {alone.ttft:.2f}s, e2e {alone.e2e:.2f}s")
        print(f"rates: {rates}")

        pts = []
        for rate in rates:
            res, wall = asyncio.run(run_lms_open_loop(LMS_URL, make, rate, n_req, seed=seed, burstiness=1.0, timeout=timeout))
            s = summarize(res, wall, slo_ttft, slo_itl, offered_rps=rate)
            pts.append({
                "rate": rate,
                **s,
                "requests": [{k: x.row()[k] for k in ("ok", "ttft_s", "e2e_s")} for x in res],
            })
            print(
                f"  -np {np_}  rate {rate:6.3f}/s  p95 TTFT {s['ttft_p95_s'] or math.nan:6.2f}s  "
                f"ITL p50 {(s['itl_p50_s'] or math.nan)*1000:5.0f}ms  xong {s['achieved_rps'] or 0:.2f}/s  "
                f"goodput {s['goodput_rps'] or 0:.3f}/s"
                f"{'' if s['stable'] else '  ⚠ hàng chờ dài ra'}"
                f"{'  lỗi ' + str(s['n_err']) if s['n_err'] else ''}"
            )
            # Ensure >= 4 rate levels per curve for verify.py before early stopping
            if len(pts) >= 4 and (
                (s["ttft_p95_s"] and s["ttft_p95_s"] > stop_factor * slo_ttft)
                or (s["stable"] is False and pts[-2].get("stable") is False)
            ):
                break
        k = knee(pts, slo_ttft)
        curves.append({"np": np_, "ctx": ctx, "points": pts, "knee_rate": k})

    print(table(
        [[c["np"], c["knee_rate"], round(max((p["goodput_rps"] or 0) for p in c["points"]), 3),
          next((f"{p['itl_p50_s']*1000:.0f}" for p in c["points"] if p["itl_p50_s"]), None)] for c in curves],
        ["-np", "knee (req/s)", "goodput max (req/s)", "ITL p50 tải nhẹ (ms)"],
    ))
    marks = []
    for c in curves:
        if c["knee_rate"] is not None:
            y = next(p["ttft_p95_s"] for p in c["points"] if p["rate"] == c["knee_rate"])
            marks.append((c["knee_rate"], y, f"knee np{c['np']}"))
    svgplot.lines(
        ROOT / "results" / "sweep.svg",
        [{"name": f"-np {c['np']}", "pts": [(p["rate"], p["ttft_p95_s"]) for p in c["points"]]} for c in curves],
        title="p95 TTFT theo tốc độ đến (open-loop, LM Studio Gemma 4 E2B)",
        xlabel="request/giây",
        ylabel="p95 TTFT (s)",
        hline=(slo_ttft, f"SLO {slo_ttft:g} s"),
        marks=marks,
        ymax=max(slo_ttft * stop_factor, slo_ttft * 1.5),
    )
    data = stamp(
        "LM Studio (llama.cpp-win-x86_64-vulkan-avx2 2.14.0)",
        model="gemma-4-E2B-it-Q4_K_M.gguf",
        slo={"ttft_p95_s": slo_ttft, "itl_s": slo_itl},
        load={"kind": "open-loop poisson", "burstiness": 1.0, "n_per_rate": n_req, "n_predict": n_predict, "prefix": "shared", "seed": seed},
        rates=rates,
        curves=curves,
    )
    save("sweep.json", data)
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=["1", "2", "3", "4", "all"], default="all")
    ap.add_argument("--turns", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--n", type=int, default=16)
    a = ap.parse_args()

    if a.task in ("1", "all"):
        run_task1()
    if a.task in ("2", "all"):
        run_task2(turns=a.turns)
    if a.task in ("3", "all"):
        run_task3(repeats=a.repeats)
    if a.task in ("4", "all"):
        run_task4(n_req=a.n)


if __name__ == "__main__":
    main()
