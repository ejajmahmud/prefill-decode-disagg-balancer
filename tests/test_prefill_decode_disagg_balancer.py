"""Unit tests for prefill-decode-disagg-balancer."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from prefill_decode_disagg_balancer import (
    DecodeWorker,
    DisaggBalancerError,
    DisaggClusterBalancer,
    InferenceRequest,
    PrefillWorker,
)
from prefill_decode_disagg_balancer.cli import main as cli_main


class TestPrefillDecodeDisaggBalancer(unittest.TestCase):
    def _balancer(self):
        return DisaggClusterBalancer(
            prefill_workers=[
                PrefillWorker("p0", tflops=312.0, queue_wait_ms=5.0),
                PrefillWorker("p1", tflops=312.0, queue_wait_ms=95.0),
            ],
            decode_workers=[
                DecodeWorker("d0", free_kv_tokens=50000, active_requests=25, max_batch_requests=64),
                DecodeWorker("d1", free_kv_tokens=60000, active_requests=2, max_batch_requests=64),
            ],
            kv_bandwidth_gbps=50.0,
        )

    def test_routes_to_least_loaded_pair(self):
        b = self._balancer()
        d = b.route_request(InferenceRequest("r1", prompt_tokens=2048, expected_output_tokens=256))
        self.assertEqual(d.prefill_worker_id, "p0")
        self.assertEqual(d.decode_worker_id, "d1")
        self.assertTrue(d.sla_met)

    def test_batch_routing_updates_queues_and_balances_skew(self):
        b = self._balancer()
        reqs = [
            InferenceRequest(f"r-{i}", prompt_tokens=1024, expected_output_tokens=128)
            for i in range(4)
        ]
        decisions, snap = b.route_batch(reqs)
        self.assertEqual(len(decisions), 4)
        self.assertEqual(snap.routed_count, 4)
        self.assertEqual(snap.sla_met_count, 4)

    def test_kv_capacity_exhaustion_raises(self):
        b = DisaggClusterBalancer(
            prefill_workers=[PrefillWorker("p0")],
            decode_workers=[DecodeWorker("d0", free_kv_tokens=500)],
        )
        with self.assertRaises(DisaggBalancerError):
            b.route_request(InferenceRequest("huge", prompt_tokens=1000, expected_output_tokens=200))

    def test_tight_sla_flags_breach(self):
        b = self._balancer()
        d = b.route_request(
            InferenceRequest("tight", prompt_tokens=8192, expected_output_tokens=128, ttft_sla_ms=10.0)
        )
        self.assertFalse(d.ttft_sla_met)
        self.assertFalse(d.sla_met)

    def test_invalid_inputs_raise_error(self):
        with self.assertRaises(DisaggBalancerError):
            DisaggClusterBalancer([], [DecodeWorker("d0")])
        with self.assertRaises(DisaggBalancerError):
            InferenceRequest("", prompt_tokens=10, expected_output_tokens=10)

    def test_cli_demo_and_input(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        demo = json.loads(buf.getvalue())
        self.assertTrue(demo["demo"])
        self.assertEqual(len(demo["decisions"]), 2)

        payload = {
            "prefill_workers": [{"worker_id": "p0", "queue_wait_ms": 0.0}],
            "decode_workers": [{"worker_id": "d0", "free_kv_tokens": 10000}],
            "requests": [{"request_id": "x1", "prompt_tokens": 512, "expected_output_tokens": 64}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "disagg.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            res = json.loads(out.getvalue())
            self.assertTrue(res["decisions"][0]["sla_met"])


if __name__ == "__main__":
    unittest.main()
