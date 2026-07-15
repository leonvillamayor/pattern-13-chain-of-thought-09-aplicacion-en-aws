"""
Patrón 13 · Chain of Thought — Episodio 9 (AWS)
El truco del doble turno: stopSequences, espacio crítico y turno user mínimo.

Materializa todo lo justificado en la sección teórica:
  · WAIT_TOKEN = " Wait"   ← espacio inicial CRÍTICO (no "Wait", no " Wait.")
  · stop_sequences = ["###FIN###"]   ← cerradura estadística del modelo
  · for i in range(n_max):           ← presupuesto reflexivo (profundidad)
  · StreamMonitor                    ← amplitud (beam), ortogonal a Wait
  · turno user mínimo: solo " Wait" o "Continúa." (sin re-prompt largo)
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Callable, Iterator

import boto3
from botocore.exceptions import ClientError


# ──────────────────────────────────────────────────────────────────────────────
# Constantes del patrón (NO redefinidas — vienen de episodios previos)
# ──────────────────────────────────────────────────────────────────────────────
WAIT_TOKEN = " Wait"          # ESPACIO INICIAL es el truco: fuerza continuación
STOP_TOKEN = "###FIN###"      # cierre estadístico; la bisagra suficiente/defendible
N_MAX = 4                     # presupuesto reflexivo; ≈1,75× coste con r=0,5

# Muletillas cognitivas y disparadores del StreamMonitor (≥3 n-gramas)
HEDGE_PATTERNS = [
    r"\bcreo que\b", r"\bquiz[áa]s\b", r"\bprobablemente\b",
    r"\bpuede que\b", r"\bentiendo que\b",
]
INFO_DENSITY_THRESHOLD = 0.15  # <15% info útil en 2/3 chunks → re-inyecta


# ──────────────────────────────────────────────────────────────────────────────
# StreamMonitor — decide si el chunk actual YA convenció
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class StreamMonitor:
    """Cuenta muletillas y mide densidad de información por chunk."""
    chunks_seen: int = 0
    hedge_hits: int = 0
    info_hits: int = 0
    trigger_history: list[str] = field(default_factory=list)

    def observe(self, chunk: str) -> None:
        self.chunks_seen += 1
        for pat in HEDGE_PATTERNS:
            if re.search(pat, chunk, flags=re.IGNORECASE):
                self.hedge_hits += 1
                self.trigger_history.append(f"hedge@{self.chunks_seen}")
                break
        # n-gramas ≥3 informativos: números + unidad, o cita explícita
        if re.search(r"\b\d+([.,]\d+)?\s?(€|kg|ms|GB|%)\b", chunk):
            self.info_hits += 1
            self.trigger_history.append(f"info@{self.chunks_seen}")

    def should_wait(self) -> bool:
        """Regla 2/3: si 2 de los últimos 3 chunks disparan hedge o info-bajo."""
        if self.chunks_seen < 3:
            return False
        recent = self.trigger_history[-3:]
        return len(recent) >= 2

    def reset(self) -> None:
        self.chunks_seen = 0
        self.hedge_hits = 0
        self.info_hits = 0
        self.trigger_history.clear()


# ──────────────────────────────────────────────────────────────────────────────
# Wrapper del doble turno sobre converse_stream (Bedrock)
# ──────────────────────────────────────────────────────────────────────────────
def double_turn_invoke(
    prompt: str,
    *,
    model_id: str = "anthropic.claude-3-5-sonnet-20240620-v1:0",
    region: str = "eu-west-1",
    n_max: int = N_MAX,
    on_chunk: Callable[[str], None] | None = None,
) -> str:
    """
    Ejecuta CoT con presupuesto reflexivo sobre Bedrock.

    Por cada vuelta i ∈ [0, n_max):
      1. Stream un turno.
      2. El StreamMonitor observa cada chunk.
      3. Si NO debe esperar y aparece STOP_TOKEN → devuelve.
      4. Si debe esperar (o no apareció STOP_TOKEN) → turno user = WAIT_TOKEN.
    """
    client = boto3.client(
        "bedrock-runtime",
        region_name=region,
        # credenciales vía env / IAM role / SSO — NUNCA hardcoded
    )

    messages: list[dict] = [{"role": "user", "content": [{"text": prompt}]}]
    full_response: list[str] = []
    monitor = StreamMonitor()

    for i in range(n_max):
        try:
            stream = client.converse_stream(
                modelId=model_id,
                messages=messages,
                inferenceConfig={"maxTokens": 1024, "temperature": 0.2},
                additionalModelRequestFields={
                    # stopSequences actúa como EOS lógico y es la cerradura
                    # que el modelo cruza cuando cree haber terminado.
                    "stop_sequences": [STOP_TOKEN],
                },
            )
        except ClientError as exc:
            raise RuntimeError(f"Bedrock converse_stream falló: {exc}") from exc

        turn_text: list[str] = []
        stopped_early = False

        for event in stream["stream"]:
            chunk = event.get("contentBlockDelta", {}).get("delta", {}).get("text", "")
            if not chunk:
                continue
            turn_text.append(chunk)
            monitor.observe(chunk)
            if on_chunk:
                on_chunk(chunk)

            if STOP_TOKEN in chunk:
                stopped_early = True
                break

        joined = "".join(turn_text)
        full_response.append(joined)

        # ── Decisión del doble turno ────────────────────────────────────────
        if stopped_early and not monitor.should_wait():
            return _finalize(full_response)

        # Re-inyección: turno user MÍNIMO (espacio crítico, sin re-prompt)
        messages.append({"role": "assistant", "content": [{"text": joined}]})
        messages.append({"role": "user", "content": [{"text": WAIT_TOKEN}]})
        monitor.reset()

    return _finalize(full_response)


def _finalize(parts: list[str]) -> str:
    return "\n\n".join(p for p in parts if p).replace(STOP_TOKEN, "").strip()


# ──────────────────────────────────────────────────────────────────────────────
# Demo — el bate-pelota de 1,10€ del episodio previo
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    pregunta = (
        "Un bate y una pelota cuestan 1,10€ en total. "
        "El bate cuesta 1,00€ más que la pelota. "
        "¿Cuánto cuesta la pelota? Piensa paso a paso."
    )
    respuesta = double_turn_invoke(pregunta, on_chunk=lambda c: print(c, end=""))
    print("\n\n— RESPUESTA FINAL —\n", respuesta)