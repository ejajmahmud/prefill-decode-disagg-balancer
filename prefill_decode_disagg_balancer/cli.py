"""CLI entrypoint for prefill-decode-disagg-balancer."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import (
    DecodeWorker,
    DisaggBalancerError,
    DisaggClusterBalancer,
    InferenceRequest,
    PrefillWorker,
)


def _demo_payload() -> Dict[str, Any]:
    return {
        "kv_bandwidth_gbps": 50.0,
        "prefill_workers": [
            {"worker_id": "prefill-0", "tflops": 312.0, "queue_wait_ms": 12.0},
            {"worker_id": "prefill-1", "tflops": 312.0, "queue_wait_ms": 48.0},
        ],
        "decode_workers": [
            {"worker_id": "decode-0", "free_kv_tokens": 50000, "active_requests": 20},
            {"worker_id": "decode-1", "free_kv_tokens": 64000, "active_requests": 4},
        ],
        "requests": [
            {"request_id": "req-1", "prompt_tokens": 2048, "expected_output_tokens": 256, "ttft_sla_ms": 300.0, "tpot_sla_ms": 30.0},
            {"request_id": "req-2", "prompt_tokens": 4096, "expected_output_tokens": 512, "ttft_sla_ms": 450.0, "tpot_sla_ms": 30.0},
        ],
    }


def _run_from_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    p_workers = [PrefillWorker(**w) for w in data.get("prefill_workers") or []]
    d_workers = [DecodeWorker(**w) for w in data.get("decode_workers") or []]
    reqs = [InferenceRequest(**r) for r in data.get("requests") or []]
    balancer = DisaggClusterBalancer(
        prefill_workers=p_workers,
        decode_workers=d_workers,
        kv_bandwidth_gbps=float(data.get("kv_bandwidth_gbps", 40.0)),
    )
    decisions, snapshot = balancer.route_batch(reqs)
    return {
        "decisions": [d.to_dict() for d in decisions],
        "snapshot": snapshot.to_dict(),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="prefill-decode-disagg-balancer",
        description="Balance disaggregated prefill and decode LLM serving pools.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in disaggregated routing demo")
    parser.add_argument("--input", type=str, help="Path to JSON file with pools and requests")
    args = parser.parse_args(argv)

    if args.demo:
        print(json.dumps({"demo": True, **_run_from_dict(_demo_payload())}, indent=2))
        return 0

    if not args.input:
        parser.error("Provide --input <file.json> or --demo")

    try:
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise DisaggBalancerError("JSON root must be an object.")
        out = _run_from_dict(raw)
    except (OSError, json.JSONDecodeError, TypeError, DisaggBalancerError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
