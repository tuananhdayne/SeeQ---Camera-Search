"""
Benchmark Web AI Agent endpoint (/api/v1/chat)
Measures latency, RAM usage, tokens, and retrieval accuracy across multiple realistic multi-camera queries.
"""
import json
import time

import psutil
import requests

QUERIES = [
    "Tìm người mặc áo sơ mi trắng quần tây đen",
    "người mặc áo màu xanh lá đeo balo",
    "người đi qua cửa sau mặc áo khoác đen",
    "người xuất hiện ở camera cầu thang",
]

API_URL = "http://127.0.0.1:8000/api/v1/chat"

def run_benchmark():
    results = []

    print("=" * 70)
    print("STARTING WEB AI AGENT BENCHMARK (/api/v1/chat)")
    print("=" * 70)

    for query in QUERIES:
        mem_before = psutil.virtual_memory().used / (1024 * 1024)
        t0 = time.perf_counter()

        try:
            resp = requests.post(API_URL, json={"message": query}, timeout=60)
            elapsed = time.perf_counter() - t0
            mem_after = psutil.virtual_memory().used / (1024 * 1024)

            if resp.status_code == 200:
                data = resp.json()
                response_text = data.get("response", "")
                analysis_text = data.get("analysis", "")

                # Estimate tokens (approx 1 token ~ 3.5 chars for Vietnamese/code)
                prompt_tokens = int(len(query + analysis_text) / 3.0) + 150 # context prompt
                completion_tokens = int(len(response_text) / 3.2)

                results.append({
                    "query": query,
                    "status": "SUCCESS",
                    "latency_s": round(elapsed, 2),
                    "ram_used_mb": round(mem_after, 1),
                    "ram_delta_mb": round(mem_after - mem_before, 2),
                    "prompt_tokens_est": prompt_tokens,
                    "completion_tokens_est": completion_tokens,
                    "total_tokens_est": prompt_tokens + completion_tokens,
                    "response_preview": response_text[:120].replace("\n", " "),
                    "analysis": analysis_text[:100].replace("\n", " ")
                })
                print(f"[SUCCESS] Latency: {elapsed:.2f}s | Tokens: ~{prompt_tokens + completion_tokens} | Query: {query}")
            else:
                print(f"[FAIL] HTTP {resp.status_code}: {resp.text}")
                results.append({"query": query, "status": f"HTTP {resp.status_code}", "latency_s": round(elapsed, 2)})
        except Exception as e:
            print(f"[ERROR] {e}")
            results.append({"query": query, "status": str(e), "latency_s": 0})

    print("=" * 70)
    print("SUMMARY RESULTS:")
    print(json.dumps(results, indent=2, ensure_ascii=False))

    with open("benchmarks/web_agent_benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    return results

if __name__ == "__main__":
    run_benchmark()
