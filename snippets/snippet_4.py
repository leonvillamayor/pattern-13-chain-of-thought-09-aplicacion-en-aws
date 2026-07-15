"""
Episodio 9 — Pattern 13: Chain of Thought en AWS
"Ley r⁴": los cuatro radios que controlan el caudal de razonamiento en Bedrock.

Mapeo (Poiseuille -> CoT -> Bedrock):
    r1  thinking_effort      ~ maxReasoningEffort / additionalModelRequestFields
    r2  beam width K         ~ num_return_sequences  (vía Inference Profile / router)
    r3  Wait budget n_max    ~ max_iterations del bucle de Wait-injection (cliente)
    r4  temperatura          ~ temperature  (la "válvula" estocástica)

Regla operativa:  Q  ~  r1^4 * r2^4 * r3^4 * r4^4
Un cambio del 10% en cualquier radio -> ~46% en Q (1.1^4 = 1.4641).

Requisitos:
    pip install boto3
    AWS_REGION configurada vía env o perfil; credenciales vía IAM Role / SSO.
    Permisos: bedrock:InvokeModel, cloudwatch:GetMetricData.
"""

from __future__ import annotations

import math
import os
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

import boto3
from botocore.exceptions import BotoCoreError, ClientError


# ---------------------------------------------------------------------------
# 1. Los cuatro radios (parámetros del "caudal" de razonamiento)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ReasoningRadii:
    """Coordenadas operativas de la válvula de razonamiento."""
    thinking_effort: float   # r1: 0.0 (sin pensar) .. 1.0 (máximo)
    beam_width: int          # r2: K, >= 1
    wait_budget: int         # r3: n_max, 2..6 (recomendado)
    temperature: float       # r4: 0.0 .. 1.0

    def validate(self) -> None:
        if not 0.0 <= self.thinking_effort <= 1.0:
            raise ValueError("thinking_effort fuera de [0,1]")
        if self.beam_width < 1:
            raise ValueError("beam_width debe ser >= 1")
        if not 2 <= self.wait_budget <= 6:
            raise ValueError("wait_budget (n_max) recomendado en [2,6]")
        if not 0.0 <= self.temperature <= 1.0:
            raise ValueError("temperature fuera de [0,1]")

    def caudal_relativo(self) -> float:
        """Q ∝ r^4 normalizado a r=1 -> Hagen-Poiseuille cognitivo."""
        self.validate()
        return (
            (self.thinking_effort or 1e-6) ** 4
            * self.beam_width ** 4
            * self.wait_budget ** 4
            * max(self.temperature, 1e-6) ** 4
        )


# ---------------------------------------------------------------------------
# 2. Cliente Bedrock con Wait-injection (cierre del bucle n_max)
# ---------------------------------------------------------------------------

WAIT_TOKEN = " Wait"   # espacio inicial crítico (visto en episodios previos)

@dataclass
class BedrockCoTClient:
    """Inferencia con presupuesto de reflexión forzada.

    Patrón: prompt -> [respuesta | Wait -> re-prompt] hasta n_max o convergencia.
    """

    model_id: str
    region: str = field(default_factory=lambda: os.getenv("AWS_REGION", "eu-west-1"))
    radii: ReasoningRadii = field(default_factory=lambda: ReasoningRadii(0.7, 1, 3, 0.2))

    def __post_init__(self) -> None:
        self.radii.validate()
        self._runtime = boto3.client("bedrock-runtime", region_name=self.region)

    def _invoke_once(self, prompt: str, *, force_wait: bool) -> str:
        """Una llamada Converse; opcionalmente inyecta ' Wait' al final."""
        body = prompt + (WAIT_TOKEN if force_wait else "")
        try:
            resp = self._runtime.converse(
                modelId=self.model_id,
                messages=[{"role": "user", "content": [{"text": body}]}],
                inferenceConfig={
                    "temperature": self.radii.temperature,
                    # En modelos compatibles, additionalModelRequestFields{"reasoning_effort":...}
                },
                additionalModelRequestFields={
                    "reasoning_effort": self.radii.thinking_effort,
                } if self.radii.thinking_effort > 0 else {},
            )
        except (BotoCoreError, ClientError) as exc:
            raise RuntimeError(f"Bedrock invoke failed: {exc}") from exc
        return resp["output"]["message"]["content"][0]["text"]

    @staticmethod
    def _score(text: str) -> float:
        """Proxy barato: longitud útil + presencia de conectores reflexivos."""
        reflexivos = ("por tanto", "sin embargo", "revisando", "en realidad")
        base = min(len(text), 2000) / 2000.0
        bonus = sum(1 for r in reflexivos if r in text.lower()) * 0.05
        return min(base + bonus, 1.0)

    def run(self, prompt: str) -> dict[str, Any]:
        """Bucle n_max con inyección de Wait y convergencia monótona."""
        history: list[dict[str, Any]] = []
        best_text, best_score = "", -1.0

        for step in range(self.radii.wait_budget):
            force = step > 0 and history[-1]["score"] < 0.75  # umbral defendible
            text = self._invoke_once(prompt, force_wait=force)
            score = self._score(text)
            improved = score > best_score
            if improved:
                best_text, best_score = text, score
            history.append({"step": step, "score": score, "improved": improved,
                            "forced_wait": force, "tokens_est": len(text) // 4})
            # Convergencia: 2 pasos sin mejora -> data gap, parar
            if len(history) >= 2 and not history[-1]["improved"] and not history[-2]["improved"]:
                break

        verdict = "suficiente" if best_score >= 0.75 else "defendible"
        return {"verdict": verdict, "best_score": best_score,
                "best_text": best_text, "trace": history}


# ---------------------------------------------------------------------------
# 3. Observabilidad: leer la dispersión real desde CloudWatch
# ---------------------------------------------------------------------------

@dataclass
class CWObserver:
    namespace: str = "AWS/Bedrock"
    region: str = field(default_factory=lambda: os.getenv("AWS_REGION", "eu-west-1"))

    def __post_init__(self) -> None:
        self._cw = boto3.client("cloudwatch", region_name=self.region)

    def latency_stats(self, model_id: str, minutes: int = 60) -> dict[str, float]:
        end = datetime.now(timezone.utc)
        start = end - timedelta(minutes=minutes)
        try:
            resp = self._cw.get_metric_data(
                MetricDataQueries=[{
                    "Id": "lat",
                    "MetricStat": {
                        "Metric": {
                            "Namespace": self.namespace,
                            "MetricName": "ModelInvocationLatency",
                            "Dimensions": [{"Name": "ModelId", "Value": model_id}],
                        },
                        "Stat": "p99",
                        "Period": 60,
                    },
                    "ReturnData": True,
                }],
                StartTime=start, EndTime=end,
            )
        except (BotoCoreError, ClientError) as exc:
            raise RuntimeError(f"CloudWatch read failed: {exc}") from exc

        values = [float(v) for v in resp["MetricDataResults"][0].get("Values", [])]
        if not values:
            return {"n": 0, "mean": 0.0, "stdev": 0.0, "cv": 0.0}
        mean = statistics.fmean(values)
        stdev = statistics.pstdev(values)
        cv = stdev / mean if mean else 0.0
        return {"n": len(values), "mean": mean, "stdev": stdev, "cv": cv}


# ---------------------------------------------------------------------------
# 4. Checklist de producción (regla operativa Hagen-Poiseuille)
# ---------------------------------------------------------------------------

def produccion_checklist(radii: ReasoningRadii, cw: dict[str, float]) -> dict[str, bool | str]:
    return {
        "thinking_effort_calibrado": radii.thinking_effort >= 0.5,
        "beam_no_explosivo":         radii.beam_width <= 4,
        "wait_budget_en_rango":      2 <= radii.wait_budget <= 6,
        "temperatura_baja":          radii.temperature <= 0.3,
        "latencia_cv_bajo":          cw.get("cv", 1.0) < 0.25,  # poca dispersión
        "comentario": ("Bien: caudal controlado" if radii.caudal_relativo() < 1e6
                       else "Mal: r⁴ disparado, revisar válvulas"),
    }


# ---------------------------------------------------------------------------
# 5. Demo end-to-end (sin credenciales reales -> modo dry-run si no hay AWS)
# ---------------------------------------------------------------------------

def main() -> None:  # pragma: no cover
    radii = ReasoningRadii(thinking_effort=0.6, beam_width=2,
                           wait_budget=3, temperature=0.2)
    print(f"Q relativo (proxy Hagen-Poiseuille): {radii.caudal_relativo():.3f}")
    print(f"Sensibilidad r⁴: 1.1^4 = {1.1**4:.4f}x por +10% en cualquier radio")

    if os.getenv("AWS_LAMBDA_FUNCTION_NAME") or os.getenv("AWS_EXECUTION_ENV"):
        client = BedrockCoTClient(model_id="anthropic.claude-3-7-sonnet-20250219-v1:0",
                                  radii=radii)
        result = client.run("Explica la ley r⁴ en dos frases.")
        print("Verdict:", result["verdict"], "score:", round(result["best_score"], 3))

        cw = CWObserver().latency_stats("anthropic.claude-3-7-sonnet-20250219-v1:0")
        print("Checklist:", produccion_checklist(radii, cw))
    else:
        print("(Dry-run: defina AWS_REGION + credenciales para invocar Bedrock.)")


if __name__ == "__main__":
    main()