"""Loopback inference service. Models are loaded once, without storing request text."""

import os, sys, json, subprocess
from pathlib import Path
from functools import lru_cache
from threading import Lock
from typing import Literal, Annotated

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / ".web_deps"), str(ROOT / ".bert_deps")]
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

app = FastAPI(
    title="AirlineIQ", version="1.0", description="Local airline sentiment analysis"
)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)
PLAN = json.loads((ROOT / "reports/final_evaluation/selection.json").read_text())
LABELS = ["negative", "neutral", "positive"]
Task = Literal["reviews", "sentences"]
Mode = Literal["primary", "cpu_fallback"]
Text = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=30000)
]
lock = Lock()


class Request(BaseModel):
    text: Text
    mode: Mode = "primary"


class Batch(BaseModel):
    texts: list[Text] = Field(min_length=1, max_length=64)
    task: Task = "reviews"
    mode: Mode = "primary"


class Explanation(Request):
    task: Task = "sentences"


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return JSONResponse(
        status_code=422,
        content={"detail": "Check the text, task, mode and batch size."},
    )


@app.get("/health")
def health():
    return {
        "service": "AirlineIQ",
        "selection": PLAN,
        "loaded": predictor.cache_info().currsize,
    }


@lru_cache(maxsize=4)
def predictor(task, mode):
    # Import torch ahead of sklearn to avoid conflicting OpenMP initialization on macOS.
    import torch

    name = PLAN[task][mode]
    if mode == "cpu_fallback":
        import joblib

        slug = name.lower().replace(" ", "_")
        model = joblib.load(ROOT / f"artifacts/traditional_ml/{task}/{slug}.joblib")
        vec = joblib.load(ROOT / f"artifacts/preprocessing/{task}/tfidf.joblib")

        def predict(texts):
            x = vec.transform(texts)
            margin = name == "Linear SVM"
            values = model.decision_function(x) if margin else model.predict_proba(x)
            return [
                pack(
                    name, v, False, "margin" if margin else "probability", x[i].nnz == 0
                )
                for i, v in enumerate(values)
            ]

        return predict
    from transformer_comparison import restore, source, LIMIT

    model = restore(name, task).eval()
    device = next(model.parameters()).device
    limit = LIMIT[task]
    if name == "DeBERTa-v3":
        import sentencepiece as sp

        tok = sp.SentencePieceProcessor(model_file=str(source(name) / "spm.model"))

        def encode(texts):
            return [[1] + x + [2] for x in tok.encode(texts, num_threads=2)]

    else:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(source(name) / "tokenizer.json"))

        def encode(texts):
            return [e.ids for e in tok.encode_batch(texts)]

    @torch.inference_mode()
    def predict(texts):
        seqs = encode(texts)
        results = [None] * len(seqs)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        size = 16 if task == "reviews" else 64
        for start in range(0, len(order), size):
            idx = order[start : start + size]
            width = min(limit, ((len(seqs[idx[-1]]) + 15) // 16) * 16)
            ids = torch.zeros((len(idx), width), dtype=torch.long)
            for j, i in enumerate(idx):
                tokens = seqs[i][:-1][: limit - 1] + [seqs[i][-1]]
                ids[j, : len(tokens)] = torch.tensor(tokens)
            x = ids.to(device)
            values = (
                model(input_ids=x, attention_mask=x.ne(0).long())
                .logits.softmax(-1)
                .cpu()
                .tolist()
            )
            for i, v in zip(idx, values):
                results[i] = pack(name, v, len(seqs[i]) > limit, "probability")
        return results

    return predict


def pack(name, values, truncated, kind, empty=False):
    scores = dict(zip(LABELS, map(float, values)))
    return dict(
        model=name,
        label=max(scores, key=scores.get),
        scores=scores,
        kind=kind,
        truncated=truncated,
        empty=empty,
    )


@lru_cache
def splitter():
    import nltk

    nltk.data.path.insert(0, str(ROOT / "data/nltk_data"))
    from nltk.tokenize import PunktTokenizer

    tok = PunktTokenizer("english")
    tok._params.abbrev_types.update(
        ["mr", "mrs", "dr", "ms", "e.g", "i.e", "etc", "vs"]
    )
    return tok


@app.post("/predict")
def predict(req: Request):
    with lock:
        parts = splitter().tokenize(req.text)
        overall = predictor("reviews", req.mode)([req.text])[0]
        labels = predictor("sentences", req.mode)(parts)
        return {
            "review": overall,
            "sentences": [dict(text=t, **p) for t, p in zip(parts, labels)],
        }


@app.post("/batch")
def batch(req: Batch):
    with lock:
        return {"predictions": predictor(req.task, req.mode)(req.texts)}


@lru_cache
def aspect_engine():
    import torch
    from aspect_sentiment import load_model

    return load_model()


@app.post("/aspects")
def aspects(req: Request):
    with lock:
        engine = aspect_engine()
        from aspect_sentiment import analyze

        try:
            return {"mentions": analyze(req.text, engine).to_dict("records")}
        except ValueError as e:
            raise HTTPException(422, str(e)) from e


@app.post("/explain")
def explain(req: Explanation):
    if len(req.text.split()) > 60 or len(req.text) > 600:
        raise HTTPException(
            422, "Use a shorter excerpt of up to 60 words and 600 characters."
        )
    with lock:
        name = PLAN[req.task][req.mode]
        # Run the section 10 code in isolation from the serving process.
        worker = """import sys,json
from explain_sentiment import classic_explanations,integrated
x=json.load(sys.stdin)
task,text=x['task'],x['text']
if x['mode']=='cpu_fallback':
    r=next(r for r in classic_explanations(task,text) if r['model']==x['name'])
else:
    from transformer_comparison import restore
    model=restore(x['name'],task).eval().requires_grad_(False)
    r=integrated(model,x['name'],task,text)
print(json.dumps(r))"""
        try:
            result = subprocess.run(
                [sys.executable, "-c", worker],
                cwd=ROOT,
                capture_output=True,
                text=True,
                input=json.dumps(dict(name=name, **req.model_dump())),
                timeout=180,
                check=True,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            raise HTTPException(
                503,
                "Explanation unavailable. Check the project dependencies and checkpoints.",
            ) from e
        return dict(words=req.text.split(), **json.loads(result.stdout))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8120, access_log=False)
