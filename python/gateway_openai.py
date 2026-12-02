"""No OpenTelemetry at all: send the model calls through NexAITrace's LLM gateway by changing one base URL.

Every call is recorded (model, tokens, cost, time, errors); the request and answer pass through unchanged and your
provider key is never stored. Works with the OpenAI SDK, and with Azure OpenAI once your admin adds your resource
(NEXAITRACE_GATEWAY_UPSTREAMS={"azure": "https://<resource>.openai.azure.com"}, then .../gateway/azure/openai/v1).

    OPENAI_API_KEY=sk-... python gateway_openai.py
Guide: https://nexaitrace.com/docs/gateway
"""

import os
import sys

from openai import OpenAI

endpoint = os.environ.get("NEXAITRACE_ENDPOINT", "http://localhost:8000").rstrip("/")
key, provider_key = os.environ.get("NEXAITRACE_KEY", ""), os.environ.get("OPENAI_API_KEY", "")
if not (key and provider_key):
    sys.exit("Set NEXAITRACE_KEY (nxt_...) and OPENAI_API_KEY. The gateway forwards to the real provider, so this "
             "example has no fake model.")

client = OpenAI(base_url=f"{endpoint}/gateway/openai/v1", api_key=provider_key,
                default_headers={"x-nexaitrace-key": key,                   # which project
                                 "x-nexaitrace-service": "gateway-example"})  # which agent (optional)
reply = client.chat.completions.create(model=os.environ.get("MODEL", "gpt-4o-mini"),
                                       messages=[{"role": "user", "content": "Say hello in five words."}])
print(reply.choices[0].message.content)
print(f"Done. Open {endpoint} → Traces (service gateway-example).")
