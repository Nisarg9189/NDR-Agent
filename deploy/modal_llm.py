"""The masking model on a Modal GPU: the same llama-server and Qwen3 4B file as on a laptop.

    uvx modal secret create ndr-llm-key LLAMA_API_KEY=<a long random string>
    uvx modal deploy deploy/modal_llm.py

Then set `NDR_LLM_URL` to the printed URL and `NDR_LLM_KEY` to the same string. The GPU stops after
`IDLE` seconds without a request, so the first request after that waits for it to start.
"""

import json
import os
import subprocess
import time
import urllib.request

import modal

MODEL = "/models/Qwen3-4B-Q4_K_M.gguf"
SOURCE = "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf"
SHA256 = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"
IDLE = 300

image = (
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:server-cuda")
    .entrypoint([])
    .apt_install("python3", "python-is-python3", "python3-pip", "wget")
    .run_commands(
        f"mkdir -p /models && wget -q -O {MODEL} {SOURCE}",
        f"echo '{SHA256}  {MODEL}' | sha256sum -c -",
    )
)

app = modal.App("ndr-llm")


def _practice(since: float) -> str:
    """Wait for the server, give it a first request, and say how long each took since `since`."""
    server = "http://127.0.0.1:8000"
    while True:
        try:
            urllib.request.urlopen(f"{server}/health", timeout=2).close()
            break
        except OSError:  # not listening yet, or 503 while it loads the model
            if time.time() - since > 300:
                raise
            time.sleep(0.05)
    healthy = time.time()
    body = {"messages": [{"role": "user", "content": "Say ok. /no_think"}], "max_tokens": 1}
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ['LLAMA_API_KEY']}",
    }
    request = urllib.request.Request(
        f"{server}/v1/chat/completions", json.dumps(body).encode(), headers
    )
    urllib.request.urlopen(request, timeout=300).close()
    return f"healthy +{healthy - since:.2f}, first completion +{time.time() - since:.2f}"


# One container at most, so a flood of requests cannot multiply the bill.
@app.cls(
    image=image,
    gpu="L4",  # a T4 takes minutes to start: it seems to compile its GPU code every time
    secrets=[modal.Secret.from_name("ndr-llm-key")],
    scaledown_window=IDLE,
    max_containers=1,
    startup_timeout=300,
    # Start from a copy of the loaded server: about 6 s from cold instead of 9.5 s. The first start
    # after a deploy makes the copy, and takes about 16 s. A new key needs a new deploy.
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
@modal.concurrent(max_inputs=4)
class Server:
    @modal.enter(snap=True)
    def load(self) -> None:
        """llama-server checks `LLAMA_API_KEY`, from the secret, on everything but `/health`."""
        entered = time.time()
        command = ["/app/llama-server", "-m", MODEL, "--host", "0.0.0.0", "--port", "8000"]
        subprocess.Popen([*command, "-c", "16384", "-np", "4", "-ngl", "99", "--jinja"])
        print(f"cold start: loaded for a snapshot, {_practice(entered)}", flush=True)

    @modal.enter(snap=False)
    def restored(self) -> None:
        print(f"cold start: ready to serve, {_practice(time.time())}", flush=True)

    @modal.web_server(8000, startup_timeout=300, label="ndr-llm-serve")
    def serve(self) -> None:
        """The server is already listening."""
