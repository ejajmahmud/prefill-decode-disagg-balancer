"""Disaggregated prefill/decode worker pool modeling and SLA-aware routing."""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


class DisaggBalancerError(ValueError):
    """Raised when worker pools or inference requests have invalid parameters."""


@dataclass
class PrefillWorker:
    """Mutable state of a disaggregated prefill worker."""

    worker_id: str
    tflops: float = 312.0
    queue_wait_ms: float = 0.0
    flops_per_token_gflop: float = 16.0
    max_queue_ms: float = 2000.0
    healthy: bool = True

    def __post_init__(self) -> None:
        if not self.worker_id:
            raise DisaggBalancerError("Prefill worker_id must be non-empty.")
        if self.tflops <= 0 or self.flops_per_token_gflop <= 0:
            raise DisaggBalancerError("tflops and flops_per_token_gflop must be positive.")
        if self.queue_wait_ms < 0:
            raise DisaggBalancerError("queue_wait_ms cannot be negative.")


@dataclass
class DecodeWorker:
    """Mutable state of a disaggregated decode worker."""

    worker_id: str
    free_kv_tokens: int = 65536
    active_requests: int = 0
    max_batch_requests: int = 64
    base_step_ms: float = 14.0
    ms_per_concurrent_req: float = 0.35
    healthy: bool = True

    def __post_init__(self) -> None:
        if not self.worker_id:
            raise DisaggBalancerError("Decode worker_id must be non-empty.")
        if self.free_kv_tokens < 0 or self.active_requests < 0:
            raise DisaggBalancerError("free_kv_tokens and active_requests must be non-negative.")
        if self.max_batch_requests <= 0 or self.base_step_ms <= 0:
            raise DisaggBalancerError("max_batch_requests and base_step_ms must be positive.")


@dataclass(frozen=True)
class InferenceRequest:
    """Incoming LLM request with KV size and TTFT/TPOT latency SLAs."""

    request_id: str
    prompt_tokens: int
    expected_output_tokens: int
    ttft_sla_ms: float = 400.0
    tpot_sla_ms: float = 35.0
    kv_bytes_per_token: int = 131072  # e.g., 32 layers * 2 * 8 heads * 128 dim * 2 bytes (128 KiB)

    def __post_init__(self) -> None:
        if not self.request_id:
            raise DisaggBalancerError("request_id must be non-empty.")
        if self.prompt_tokens <= 0 or self.expected_output_tokens <= 0:
            raise DisaggBalancerError("prompt_tokens and expected_output_tokens must be positive.")
        if self.ttft_sla_ms <= 0 or self.tpot_sla_ms <= 0 or self.kv_bytes_per_token <= 0:
            raise DisaggBalancerError("SLA thresholds and kv_bytes_per_token must be positive.")

    @property
    def total_kv_tokens_needed(self) -> int:
        return self.prompt_tokens + self.expected_output_tokens

    @property
    def kv_transfer_megabytes(self) -> float:
        return (self.prompt_tokens * self.kv_bytes_per_token) / (1024.0 * 1024.0)


@dataclass(frozen=True)
class RoutingDecision:
    """Selected (PrefillWorker, DecodeWorker) pair and predicted SLA telemetry."""

    request_id: str
    prefill_worker_id: str
    decode_worker_id: str
    prefill_compute_ms: float
    kv_transfer_ms: float
    predicted_ttft_ms: float
    predicted_tpot_ms: float
    ttft_sla_met: bool
    tpot_sla_met: bool
    sla_met: bool
    composite_cost: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "prefill_worker_id": self.prefill_worker_id,
            "decode_worker_id": self.decode_worker_id,
            "prefill_compute_ms": round(self.prefill_compute_ms, 3),
            "kv_transfer_ms": round(self.kv_transfer_ms, 3),
            "predicted_ttft_ms": round(self.predicted_ttft_ms, 3),
            "predicted_tpot_ms": round(self.predicted_tpot_ms, 3),
            "ttft_sla_met": self.ttft_sla_met,
            "tpot_sla_met": self.tpot_sla_met,
            "sla_met": self.sla_met,
            "composite_cost": round(self.composite_cost, 4),
        }


@dataclass(frozen=True)
class ClusterSnapshot:
    """Summary of cluster queue balance and SLA compliance after routing."""

    routed_count: int
    sla_met_count: int
    sla_compliance_rate: float
    prefill_queue_skew: float
    decode_load_skew: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "routed_count": self.routed_count,
            "sla_met_count": self.sla_met_count,
            "sla_compliance_rate": round(self.sla_compliance_rate, 4),
            "prefill_queue_skew": round(self.prefill_queue_skew, 4),
            "decode_load_skew": round(self.decode_load_skew, 4),
        }


class DisaggClusterBalancer:
    """Routes requests across disaggregated prefill and decode worker pools."""

    def __init__(
        self,
        prefill_workers: Sequence[PrefillWorker],
        decode_workers: Sequence[DecodeWorker],
        kv_bandwidth_gbps: float = 40.0,
        kv_transfer_overhead_ms: float = 1.5,
    ) -> None:
        if not prefill_workers or not decode_workers:
            raise DisaggBalancerError("Both prefill_workers and decode_workers must be non-empty.")
        if kv_bandwidth_gbps <= 0 or kv_transfer_overhead_ms < 0:
            raise DisaggBalancerError("kv_bandwidth_gbps must be > 0 and overhead >= 0.")
        self.prefill_workers: List[PrefillWorker] = list(prefill_workers)
        self.decode_workers: List[DecodeWorker] = list(decode_workers)
        self.kv_bandwidth_gbps = kv_bandwidth_gbps
        self.kv_transfer_overhead_ms = kv_transfer_overhead_ms
        self._decisions: List[RoutingDecision] = []

    def _estimate_prefill_ms(self, worker: PrefillWorker, req: InferenceRequest) -> float:
        total_gflops = req.prompt_tokens * worker.flops_per_token_gflop
        # tflops * 1000 gflops/s => ms = (total_gflops / (tflops * 1000)) * 1000 = total_gflops / tflops
        return total_gflops / worker.tflops

    def _estimate_kv_transfer_ms(self, req: InferenceRequest) -> float:
        total_bytes = req.prompt_tokens * req.kv_bytes_per_token
        bytes_per_ms = (self.kv_bandwidth_gbps * 1e9) / 1000.0
        return self.kv_transfer_overhead_ms + (total_bytes / bytes_per_ms)

    def _estimate_decode_tpot_ms(self, worker: DecodeWorker) -> float:
        next_active = worker.active_requests + 1
        return worker.base_step_ms + (next_active * worker.ms_per_concurrent_req)

    def route_request(self, req: InferenceRequest, reserve_capacity: bool = True) -> RoutingDecision:
        """Select optimal (prefill, decode) pair and optionally update worker reservations."""
        eligible_prefill = [w for w in self.prefill_workers if w.healthy and w.queue_wait_ms <= w.max_queue_ms]
        if not eligible_prefill:
            raise DisaggBalancerError("No healthy prefill workers within queue cap.")

        eligible_decode = [
            w
            for w in self.decode_workers
            if w.healthy
            and w.active_requests < w.max_batch_requests
            and w.free_kv_tokens >= req.total_kv_tokens_needed
        ]
        if not eligible_decode:
            raise DisaggBalancerError("No healthy decode workers with sufficient KV cache and batch capacity.")

        kv_xfer_ms = self._estimate_kv_transfer_ms(req)
        best_decision: Optional[RoutingDecision] = None

        for pw in eligible_prefill:
            p_compute = self._estimate_prefill_ms(pw, req)
            ttft = pw.queue_wait_ms + p_compute + kv_xfer_ms
            ttft_ratio = ttft / req.ttft_sla_ms
            ttft_breach_penalty = max(0.0, ttft_ratio - 1.0) * 8.0

            for dw in eligible_decode:
                tpot = self._estimate_decode_tpot_ms(dw)
                tpot_ratio = tpot / req.tpot_sla_ms
                tpot_breach_penalty = max(0.0, tpot_ratio - 1.0) * 8.0

                batch_util = (dw.active_requests + 1) / float(dw.max_batch_requests)
                kv_pressure = 1.0 - ((dw.free_kv_tokens - req.total_kv_tokens_needed) / max(dw.free_kv_tokens, 1))
                cost = (0.45 * ttft_ratio) + (0.35 * tpot_ratio) + (0.10 * batch_util) + (0.10 * kv_pressure) + ttft_breach_penalty + tpot_breach_penalty

                ttft_ok = ttft <= req.ttft_sla_ms
                tpot_ok = tpot <= req.tpot_sla_ms
                cand = RoutingDecision(
                    request_id=req.request_id,
                    prefill_worker_id=pw.worker_id,
                    decode_worker_id=dw.worker_id,
                    prefill_compute_ms=p_compute,
                    kv_transfer_ms=kv_xfer_ms,
                    predicted_ttft_ms=ttft,
                    predicted_tpot_ms=tpot,
                    ttft_sla_met=ttft_ok,
                    tpot_sla_met=tpot_ok,
                    sla_met=(ttft_ok and tpot_ok),
                    composite_cost=cost,
                )
                if best_decision is None or cand.composite_cost < best_decision.composite_cost:
                    best_decision = cand

        assert best_decision is not None
        if reserve_capacity:
            pw_sel = next(w for w in self.prefill_workers if w.worker_id == best_decision.prefill_worker_id)
            dw_sel = next(w for w in self.decode_workers if w.worker_id == best_decision.decode_worker_id)
            pw_sel.queue_wait_ms += best_decision.prefill_compute_ms
            dw_sel.active_requests += 1
            dw_sel.free_kv_tokens -= req.total_kv_tokens_needed
        self._decisions.append(best_decision)
        return best_decision

    def route_batch(self, requests: Sequence[InferenceRequest]) -> Tuple[List[RoutingDecision], ClusterSnapshot]:
        """Route a sequence of requests and return decisions with cluster skew metrics."""
        decisions = [self.route_request(r, reserve_capacity=True) for r in requests]
        sla_ok = sum(1 for d in self._decisions if d.sla_met)
        p_queues = [w.queue_wait_ms for w in self.prefill_workers if w.healthy]
        d_loads = [w.active_requests / float(w.max_batch_requests) for w in self.decode_workers if w.healthy]
        p_mean = sum(p_queues) / len(p_queues) if p_queues else 0.0
        d_mean = sum(d_loads) / len(d_loads) if d_loads else 0.0
        p_skew = (max(p_queues) / p_mean) if p_mean > 1e-9 else 1.0
        d_skew = (max(d_loads) / d_mean) if d_mean > 1e-9 else 1.0
        snap = ClusterSnapshot(
            routed_count=len(self._decisions),
            sla_met_count=sla_ok,
            sla_compliance_rate=(sla_ok / len(self._decisions)) if self._decisions else 1.0,
            prefill_queue_skew=p_skew,
            decode_load_skew=d_skew,
        )
        return decisions, snap
