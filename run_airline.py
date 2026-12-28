"""Start both local services from VS Code or the project terminal."""

from pathlib import Path
import os, sys, subprocess, time, socket, webbrowser
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8501"


def start():
    for port in (8120, 8501):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(
                    f"Local port {port} is in use. Check for an existing instance."
                )
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    procs = []
    try:
        for args, endpoint in [
            (["airline_api.py"], "http://127.0.0.1:8120/health"),
            (
                [
                    "-m",
                    "streamlit",
                    "run",
                    "airline_app.py",
                    "--server.port=8501",
                    "--server.address=127.0.0.1",
                ],
                URL + "/_stcore/health",
            ),
        ]:
            proc = subprocess.Popen([sys.executable, *args], cwd=ROOT, env=env)
            procs.append(proc)
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError(f"{args} stopped during startup")
                try:
                    with urlopen(endpoint, timeout=1) as r:
                        if r.status == 200:
                            break
                except OSError:
                    time.sleep(0.25)
            else:
                raise RuntimeError(f"No response from {endpoint}")
        print("AirlineIQ is ready at", URL, flush=True)
        if "--open" in sys.argv:
            webbrowser.open(URL)
        while all(p.poll() is None for p in procs):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(6)
                except subprocess.TimeoutExpired:
                    p.kill()


if __name__ == "__main__":
    start()
