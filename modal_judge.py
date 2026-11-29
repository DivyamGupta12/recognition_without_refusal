"""LLM judge served on Modal: vLLM's OpenAI-compatible server, deployed by ``judges.llm_client()``.

The endpoint is public but requires the bearer key held in the Modal secret ``safety-judge-key``.
Override the model with ``JUDGE_MODEL`` / ``JUDGE_REVISION`` / ``JUDGE_GPU`` at deploy time.
"""
import os

import modal

MODEL_NAME = os.environ.get("JUDGE_MODEL", "google/gemma-4-26B-A4B-it")
MODEL_REVISION = os.environ.get("JUDGE_REVISION", "47b6801b24d15ff9bcd8c96dfaea0be9ed3a0301")
GPU = os.environ.get("JUDGE_GPU", "H200")
PORT = 8000
MINUTES = 60

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0", "transformers==5.8.1")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "JUDGE_MODEL": MODEL_NAME, "JUDGE_REVISION": MODEL_REVISION})
)
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App("safety-judge")


@app.function(image=image, volumes={"/root/.cache/huggingface": hf_cache}, secrets=[modal.Secret.from_name("safety-judge-key")],
              timeout=90 * MINUTES)
def download():
    """Fetch the weights into the shared volume once, so the server only loads them (its start-up is time-limited)."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(MODEL_NAME, revision=MODEL_REVISION, ignore_patterns=["*.pt", "*.bin", "original/*"])
    hf_cache.commit()
    print("weights ready:", path)


@app.server(
    image=image,
    gpu=GPU,
    scaledown_window=10 * MINUTES,
    startup_timeout=30 * MINUTES,
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    secrets=[modal.Secret.from_name("safety-judge-key")],
    port=PORT,
    target_concurrency=64,
    unauthenticated=True,
)
class Server:
    @modal.enter()
    def start(self):
        import json
        import subprocess

        cmd = ["vllm", "serve", MODEL_NAME, "--revision", MODEL_REVISION, "--served-model-name", "judge",
               "--host", "0.0.0.0", "--port", str(PORT),
               "--max-model-len", "8192", "--enforce-eager", "--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0, "audio": 0})]
        self.process = subprocess.Popen(cmd, env={**os.environ, "VLLM_API_KEY": os.environ["JUDGE_API_KEY"]})

    @modal.exit()
    def stop(self):
        self.process.terminate()
