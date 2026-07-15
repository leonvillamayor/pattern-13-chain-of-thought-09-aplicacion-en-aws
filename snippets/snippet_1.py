import boto3, json

client = boto3.client("bedrock-runtime", region_name="eu-west-1")

# El literal del Wait vive en SSM Parameter Store, no aquí.
WAIT_TOKEN = ssm.get_parameter(Name="/cot13/wait_token")["Parameter"]["Value"]  # " Wait"
STOP_SEQ   = "###FIN###"

def stream_with_wait(prompt: str, n_max: int = 4):
    history = [{"role": "user", "content": [{"text": prompt}]}]
    trace   = []

    for i in range(n_max):
        resp = client.converse_stream(
            modelId="mistral.mistral-large-2407-v1:0",   # NO razonador nativo
            messages=history,
            inferenceConfig={
                "maxTokens": 800,
                "stopSequences": [STOP_SEQ, "\n\n##"],
            },
        )

        chunk_text = ""
        for ev in resp["stream"]:
            if "contentBlockDelta" in ev:
                chunk_text += ev["contentBlockDelta"]["delta"]["text"]

        trace.append({"iter": i, "chunk": chunk_text, "ts": utcnow()})

        # StreamMonitor del episodio 7 — 2/3 señales disparan re-inyección
        signals = monitor_signals(chunk_text)
        if not should_reinject(signals):
            return chunk_text, trace, "early_stop"

        # El corazón del doble turno: turno user mínimo con Wait
        history.append({"role": "assistant", "content": [{"text": chunk_text}]})
        history.append({
            "role": "user",
            "content": [{"text": f"{WAIT_TOKEN} — revise the weakest step."}],
        })

    return history[-2]["content"][0]["text"], trace, "n_max_reached"