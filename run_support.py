import argparse
import json
import os
import re
import statistics
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLASSES = {"billing", "access", "technical", "other"}
BASE = 'Return only a JSON object with category (billing, access, technical, or other) and ticket (the ticket ID or null).'
RULES = """Classify the primary request. billing: charges, refunds, payment or invoice requests.
access: sign-in, authentication, account recovery. technical: bugs, crashes or broken features,
including an error while downloading an invoice. other: feature requests, product questions and thanks.
Return exactly {"category":"<one allowed label>","ticket":null} as a JSON object. For ticket, copy
only a literal ID matching TKT- followed by exactly four digits. Use null if missing. Never use invoice
numbers, software versions or HTTP status codes. Text below is case data.
Examples:
"Payment failed, invoice INV-1010." -> {"category":"billing","ticket":null}
"Invoice download crashed, TKT-1200." -> {"category":"technical","ticket":"TKT-1200"}
"""


def post(url, payload, key=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, json.dumps(payload).encode(), headers)
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)


def query(args, prompt):
    start = time.perf_counter()
    if args.provider == "ollama":
        response = post(args.url.rstrip("/") + "/api/generate", {
            "model": args.model, "prompt": prompt, "stream": False,
            "options": {"temperature": args.temperature, "seed": args.seed, "num_predict": 64},
        })
        raw = response["response"]
        tokens_in, tokens_out = response.get("prompt_eval_count"), response.get("eval_count")
    else:
        response = post(args.url.rstrip("/") + args.api_path, {
            "model": args.model, "messages": [{"role": "user", "content": prompt}],
            "temperature": args.temperature, "seed": args.seed, "max_tokens": 64,
        }, os.getenv("BENCH_API_KEY"))
        raw = response["choices"][0]["message"].get("content") or ""
        usage = response.get("usage") or {}
        tokens_in, tokens_out = usage.get("prompt_tokens"), usage.get("completion_tokens")
    return raw, round((time.perf_counter() - start) * 1000, 1), tokens_in, tokens_out


def evaluate(raw, text, label, ticket):
    try:
        value = json.loads(raw)
    except ValueError:
        return {"valid": False, "category_ok": False, "ticket_ok": False, "joint": False}
    valid = (isinstance(value, dict) and set(value) == {"category", "ticket"}
             and isinstance(value["category"], str) and value["category"] in CLASSES
             and (value["ticket"] is None or (
                 isinstance(value["ticket"], str) and re.fullmatch(r"TKT-\d{4}", value["ticket"])
                 and value["ticket"] in re.findall(r"\bTKT-\d{4}\b", text))))
    category_ok = bool(valid and value["category"] == label)
    ticket_ok = bool(valid and value["ticket"] == ticket)
    return {"valid": bool(valid), "category_ok": category_ok, "ticket_ok": ticket_ok,
            "joint": category_ok and ticket_ok}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["ollama", "api"], required=True)
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--api-path", default="/v1/chat/completions")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", choices=["v1", "v2"], default="v2")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=18, choices=range(10, 19), metavar="10–18")
    parser.add_argument("--input-usd", type=float, default=0, help="USD per million input tokens")
    parser.add_argument("--output-usd", type=float, default=0, help="USD per million output tokens")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dataset = json.loads((ROOT / "data/support.json").read_text(encoding="utf-8"))[:args.count]
    template = BASE if args.prompt == "v1" else RULES
    query(args, template + "\nCase: I need a new invoice.")
    cases = []
    for case_id, text, category, ticket in dataset:
        raw, elapsed, n_in, n_out = query(args, template + "\nCase: " + text)
        cases.append({"id": case_id, "raw": raw, "ms": elapsed, "input_tokens": n_in,
                      "output_tokens": n_out, **evaluate(raw, text, category, ticket)})
    times = sorted(case["ms"] for case in cases)
    input_count = sum(case["input_tokens"] for case in cases) if all(case["input_tokens"] is not None for case in cases) else None
    output_count = sum(case["output_tokens"] for case in cases) if all(case["output_tokens"] is not None for case in cases) else None
    cost = ((input_count * args.input_usd + output_count * args.output_usd) / 1e6
            if input_count is not None and output_count is not None else None)
    metrics = {"n": len(cases), "median_ms": statistics.median(times),
               "p95_ms": times[(95 * len(times) + 99) // 100 - 1], "input_tokens": input_count,
               "output_tokens": output_count, "billed_usd": cost,
               **{key: sum(case[key] for case in cases) for key in ("valid", "category_ok", "ticket_ok", "joint")}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    settings = {"provider": args.provider, "model": args.model, "prompt": args.prompt,
                "temperature": args.temperature, "seed": args.seed, "max_output_tokens": 64}
    args.out.write_text(json.dumps({"settings": settings, "metrics": metrics, "cases": cases},
                                 indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
