"""
Episodio 9 — Pattern 13: Chain of Thought aplicado a AWS.
Producción en CloudWatch: distinguir un Wait bueno de uno roto.

Este módulo extiende los episodios previos (Wait-injection, n_max, StreamMonitor)
a la API real de Amazon Bedrock (converse_stream) + CloudWatch Logs Insights.
Bedrock no expone logits, pero sí requestId, inputTokenCount, outputTokenCount
y el stream de tokens — cuatro señales suficientes para reconstruir el trace.
"""

from __future__ import annotations

import json
import os
import re
import time
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterator, Literal

import boto3
from botocore.config import Config


# ---------------------------------------------------------------------------
# Configuración (sin credenciales hardcodeadas: usa la cadena estándar de boto3)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BedrockWaitConfig:
    model_id: str = "anthropic.claude-3-5-sonnet-20240620-v1:0"
    region: str = os.getenv("AWS_REGION", "eu-west-1")
    log_group: str = "/aws/bedrock/wait-loop"
    log_stream: str = field(default_factory=lambda: f"wait-{int(time.time())}")
    n_max: int = 4                       # episodios previos: 2–6
    wait_token: str = " Wait"            # espacio inicial crítico
    stop_markers: tuple[str, ...] = ("###FIN###",)
    # Heurísticas del monitor (ya establecidas)
    filler_lexicon: tuple[str, ...] = (
        "however", "on second thought", "let me reconsider",
        "actually", "wait,", "hmm", "that said",
    )
    info_ratio_threshold: float = 0.15   # <15% dispara


# ---------------------------------------------------------------------------
# A. Logger estructurado a CloudWatch Logs (BatchPutLogEvents)
# ---------------------------------------------------------------------------

class CloudWatchTraceLogger:
    """Emite un evento JSON por token stream + un evento de resumen al cierre."""

    def __init__(self, cfg: BedrockWaitConfig):
        self.cfg = cfg
        self.client = boto3.client(
            "logs",
            region_name=cfg.region,
            config=Config(retries={"max_attempts": 3, "mode": "adaptive"}),
        )
        self._ensure_group_and_stream()
        self._buffer: list[dict] = []
        self._seq_token: str | None = None

    def _ensure_group_and_stream(self) -> None:
        try:
            self.client.create_log_stream(
                logGroupName=self.cfg.log_group,
                logStreamName=self.cfg.log_stream,
            )
        except self.client.exceptions.ResourceAlreadyExistsException:
            pass

    def emit(self, event_type: str, payload: dict) -> None:
        record = {
            "ts": int(time.time() * 1000),
            "type": event_type,
            **payload,
        }
        self._buffer.append(
            {"timestamp": record["ts"], "message": json.dumps(record, ensure_ascii=False)}
        )
        # Flush cada 25 eventos para no saturar el batch (límite 1MB / 10k eventos)
        if len(self._buffer) >= 25:
            self.flush()

    def flush(self) -> None:
        if not self._buffer:
            return
        kwargs = dict(
            logGroupName=self.cfg.log_group,
            logStreamName=self.cfg.log_stream,
            logEvents=self._buffer,
        )
        if self._seq_token:
            kwargs["sequenceToken"] = self._seq_token
        resp = self.client.put_log_events(**kwargs)
        self._seq_token = resp.get("nextSequenceToken")
        self._buffer.clear()

    def query(self, query: str, limit: int = 1000) -> list[dict]:
        start = self.client.start_query(
            logGroupName=self.cfg.log_group,
            startTime=int(time.time() * 3600) - 7 * 24,  # últimos 7 días
            endTime=int(time.time()) + 60,
            queryString=query,
            limit=limit,
        )
        qid = start["queryId"]
        while True:
            r = self.client.get_query_results(queryId=qid)
            if r["status"] in ("Complete", "Failed", "Cancelled"):
                break
            time.sleep(0.5)
        return [
            {f["field"]: f["value"] for f in row}
            for row in r.get("results", [])
        ]


# ---------------------------------------------------------------------------
# B. Captura de requestId vía event handler de botocore
# ---------------------------------------------------------------------------

def make_bedrock_client(cfg: BedrockWaitConfig):
    """Crea bedrock-runtime capturando x-amzn-requestid por stream."""
    client = boto3.client(
        "bedrock-runtime",
        region_name=cfg.region,
        config=Config(
            retries={"max_attempts": 3, "mode": "adaptive"},
            read_timeout=120,
        ),
    )
    captured: dict[str, str] = {}

    def on_response_received(request, response, **_):
        rid = response.headers.get("x-amzn-requestid")
        if rid:
            captured["requestId"] = rid

    client.meta.events.register("response-received.*", on_response_received)
    client._captured_request_id = captured  # type: ignore[attr-defined]
    return client


# ---------------------------------------------------------------------------
# C. StreamMonitor (episodios previos: muletillas + n-gramas ≥3 + info ratio)
# ---------------------------------------------------------------------------

@dataclass
class MonitorVerdict:
    fillers_hit: int
    ngram_repeats: int
    info_ratio: float
    triggered: bool
    reason: str


class StreamMonitor:
    """Regla 2-de-3 ya establecida: filler ∨ ngram ∨ info_ratio."""

    def __init__(self, cfg: BedrockWaitConfig, prompt_tokens: int):
        self.cfg = cfg
        self.prompt_tokens = max(prompt_tokens, 1)
        self.text = ""

    def update(self, token: str) -> None:
        self.text += token

    def verdict(self) -> MonitorVerdict:
        lower = self.text.lower()
        fillers = sum(lower.count(f) for f in self.cfg.filler_lexicon)

        tokens = re.findall(r"\w+", lower)
        ngram_counts = Counter(tuple(tokens[i:i + 3]) for i in range(len(tokens) - 2))
        repeats = sum(1 for c in ngram_counts.values() if c >= 2)

        # info_ratio ≈ tokens informativos / tokens prompt (proxy ligero)
        info_tokens = len({t for t in tokens if len(t) > 3})
        info_ratio = info_tokens / self.prompt_tokens

        info_low = info_ratio < self.cfg.info_ratio_threshold
        triggers = sum([fillers > 0, repeats > 0, info_low])
        triggered = triggers >= 2
        reason = (
            f"fillers={fillers} repeats={repeats} info_ratio={info_ratio:.3f} "
            f"triggers={triggers}/3"
        )
        return MonitorVerdict(fillers, repeats, info_ratio, triggered, reason)


# ---------------------------------------------------------------------------
# D. Bucle Wait-injection sobre Bedrock (converse_stream)
# ---------------------------------------------------------------------------

@dataclass
class LoopResult:
    iterations: int
    hit_n_max: bool
    final_text: str
    monitor_history: list[MonitorVerdict]
    usage_history: list[dict]
    request_id: str | None


def run_wait_loop(
    cfg: BedrockWaitConfig,
    system_prompt: str,
    user_prompt: str,
) -> LoopResult:
    client = make_bedrock_client(cfg)
    logger = CloudWatchTraceLogger(cfg)
    monitor_history: list[MonitorVerdict] = []
    usage_history: list[dict] = []
    current_user = user_prompt
    final_text = ""
    request_id: str | None = None

    for i in range(cfg.n_max):
        monitor = StreamMonitor(cfg, prompt_tokens=len(user_prompt.split()))
        response_chunks: list[str] = []

        response = client.converse_stream(
            modelId=cfg.model_id,
            messages=[{"role": "user", "content": [{"text": current_user}]}],
            system=[{"text": system_prompt}],
            inferenceConfig={"maxTokens": 1024, "temperature": 0.2},
        )

        for event in response["stream"]:
            if "contentBlockDelta" in event:
                tok = event["contentBlockDelta"]["delta"]["text"]
                response_chunks.append(tok)
                monitor.update(tok)
                logger.emit("token", {"i": i, "tok": tok})
            elif "metadata" in event:
                usage = event["metadata"].get("usage", {})
                usage_history.append(usage)
                logger.emit("usage", {"i": i, **usage})

        partial = "".join(response_chunks).strip()
        # Corte por marcador de cierre (episodios previos: stop=###FIN###)
        for stop in cfg.stop_markers:
            if stop in partial:
                partial = partial.split(stop)[0].strip()

        verdict = monitor.verdict()
        monitor_history.append(verdict)
        logger.emit(
            "verdict",
            {"i": i, "triggered": verdict.triggered, "reason": verdict.reason},
        )

        # Captura tardía del requestId (lo emite el último response-received)
        request_id = client._captured_request_id.get("requestId", request_id)  # type: ignore[attr-defined]

        # 2 intentos y salir si converge (regla del curso: sin mejora = data gap)
        if not verdict.triggered or i == cfg.n_max - 1:
            final_text = partial
            logger.emit("final", {"i": i, "text": partial})
            logger.flush()
            return LoopResult(
                iterations=i + 1,
                hit_n_max=(i == cfg.n_max - 1 and verdict.triggered),
                final_text=final_text,
                monitor_history=monitor_history,
                usage_history=usage_history,
                request_id=request_id,
            )

        # Wait-injection: forzar reflexión y re-beam
        current_user = (
            f"{partial}\n\n{cfg.wait_token}\nReconsidera y mejora la respuesta anterior."
        )
        logger.emit("wait_injected", {"i": i, "wait_token": cfg.wait_token})

    logger.flush()
    return LoopResult(
        iterations=cfg.n_max,
        hit_n_max=True,
        final_text=final_text,
        monitor_history=monitor_history,
        usage_history=usage_history,
        request_id=request_id,
    )


# ---------------------------------------------------------------------------
# E. Logs Insights: reconstruir el trace desde CloudWatch
# ---------------------------------------------------------------------------

RECONSTRUCT_QUERY = """
fields @timestamp, type, i, tok, triggered, reason, inputTokens, outputTokens
| filter @logStream = '{stream}'
| sort @timestamp asc
| limit 5000
""".strip()


def reconstruct_trace(logger: CloudWatchTraceLogger, log_stream: str) -> list[dict]:
    rows = logger.query(RECONSTRUCT_QUERY.format(stream=log_stream))
    trace: list[dict] = []
    for r in rows:
        try:
            trace.append(json.loads(r.get("@message", "{}")))
        except json.JSONDecodeError:
            continue
    return trace


# ---------------------------------------------------------------------------
# F. Clasificador: Wait bueno vs Wait roto (producción)
# ---------------------------------------------------------------------------

WaitQuality = Literal["good_wait", "broken_wait", "insufficient_data"]


def classify_wait_quality(result: LoopResult) -> tuple[WaitQuality, str]:
    """
    Reglas operativas (ya enseñadas en el curso):
      - Wait BUENO  : converge en 1–2 iteraciones, monótono, CAMBIA la respuesta.
      - Wait ROTO   : >30% iteraciones a n_max, OSCILA, o confirma sin cambiar.
      - Insuficiente: monitor nunca disparó.
    """
    if not result.monitor_history:
        return "insufficient_data", "monitor nunca disparó"

    triggered = [v.triggered for v in result.monitor_history]
    if not any(triggered):
        return "insufficient_data", "ningún iteración requirió reflexión"

    n = result.iterations
    hit_n_max_ratio = 1.0 if result.hit_n_max else 0.0
    iterations_triggered = sum(triggered)

    # Oscilación: la respuesta "final" aparece textualmente en iteraciones previas
    final = result.final_text.strip()
    # (simplificación operativa: si más del 30% de iteraciones llegaron a n_max)
    # En producción, la oscilación se mide con embeddings; aquí usamos proxy
    # sobre el ratio de disparos.
    ratio_triggered = iterations_triggered / n

    if hit_n_max_ratio > 0 and ratio_triggered >= 0.5:
        return (
            "broken_wait",
            f"hit_n_max={hit_n_max_ratio} ratio_triggered={ratio_triggered:.2f}",
        )

    # Monotonía proxy: la longitud de usage debe crecer entre iteraciones activas
    growths: list[float] = []
    prev = None
    for v, u in zip(result.monitor_history, result.usage_history):
        if v.triggered:
            curr = u.get("outputTokens", 0)
            if prev is not None:
                growths.append(curr - prev)
            prev = curr
    if growths and statistics.mean(growths) <= 0:
        return "broken_wait", f"uso no crece entre re-beams: {growths}"

    return "good_wait", f"convergió en {n} iter., ratio_triggered={ratio_triggered:.2f}"


# ---------------------------------------------------------------------------
# G. Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cfg = BedrockWaitConfig()
    result = run_wait_loop(
        cfg,
        system_prompt="Eres un analista. Razona paso a paso antes de responder.",
        user_prompt="¿Cuánto tarda un electrón en atravesar un cable de 1m a deriva?",
    )
    quality, why = classify_wait_quality(result)
    print(f"requestId={result.request_id}")
    print(f"iter={result.iterations} hit_n_max={result.hit_n_max}")
    print(f"usage_final={result.usage_history[-1] if result.usage_history else None}")
    print(f"calidad={quality} :: {why}")
    print("--- respuesta final ---")
    print(result.final_text[:600])