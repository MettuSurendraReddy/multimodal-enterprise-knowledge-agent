# AI Governance RAG Portfolio Project

This project builds a grounded retrieval-and-generation pipeline over a curated set of public AI governance and security documents. It is designed as a portfolio-grade demo for evaluating whether an LLM can answer governance questions using cited evidence instead of unsupported memory.

## What this project does

- Cleans and chunks a fixed set of public AI governance/security PDFs
- Retrieves passages with BM25 and identifier boosting, balancing candidates across explicitly named sources in multi-document questions
- Verifies a persistent ChromaDB vector store against the exact ranking logic
- Generates grounded answers with citations canonicalized to document titles and verified page ranges
- Runs a frozen 20-question benchmark and reports correctness/faithfulness
- Provides a small local demo app for interactive use

## Project status

The benchmark run is complete and the weak-case fixes were re-checked against the frozen questions.

Current benchmark summary:
- Retrieval pass: 18/19
- Correctness: 20/20
- Faithfulness: 20/20

## Repository structure

- `evaluation_set.csv` — frozen benchmark questions used for validation
- `retrieval_eval.py` — retrieval benchmark and exact-ranking logic
- `vector_store.py` — persistent ChromaDB build and parity verification
- `answer_generation.py` — grounded answer generation with strict JSON output
- `full_eval.py` — first-pass evaluation runner
- `demo_app.py` — small local browser UI for asking questions
- `results/` — generated benchmark outputs and answer files

## Local setup

1. Open a terminal in this project folder.
2. Create a virtual environment if needed.
3. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

4. Set any required API keys for the model providers used by the generation stage:

```bash
set GROQ_API_KEY=...
set GEMINI_API_KEY=...
```

On Linux/macOS, use `export` instead of `set`.

## Run the local demo

```bash
python demo_app.py
```

Then open:

```text
http://localhost:8000/
```

## Run the full evaluation

```bash
python full_eval.py
```

This reads the frozen question set and writes the benchmark summary to `results/full_eval.csv`.

## Run a live answer evaluation

The frozen `evaluation_set.csv` includes lookup, table, figure-only, multi-document, not-covered, and explicit-negative questions. Keep this regression set unchanged when comparing runs; it is not a held-out test set. Some IDs use documented rule-based answers, which the report labels separately from Gemini/Groq output.

Live evaluation calls may incur provider charges. Keep your keys in the ignored local `.env` file and explicitly opt in:

```powershell
python evaluate_answers.py --live --env-file .env --limit 3
python evaluate_answers.py --live --env-file .env
```

Alternatively, set `GEMINI_API_KEY` and/or `GROQ_API_KEY` in the current process environment and omit `--env-file`.

The runner writes timestamped CSV and JSON reports in `results/`. Reports include provider attempts and error types, response latency, and whether each citation matches a retrieved document and page. Citation matching is a mechanical check, not proof that the cited text supports the claim. Correctness and faithfulness columns are left for human review; no automatic answer-quality score is claimed. Generated live-evaluation reports are git-ignored.

## Container and local Kubernetes deployment

The demo can run in Docker and on a local Kubernetes cluster using [kind](https://kind.sigs.k8s.io/). Local kind deployment does not create cloud resources or incur cloud hosting charges. Docker Desktop must be running.

For live model answers, create a local `.env` file containing `GEMINI_API_KEY=...` and/or `GROQ_API_KEY=...`. Keep it private; `.dockerignore` excludes environment files from the build context.

Build and run the container:

```powershell
docker build -t ai-governance-rag:local .
docker run --rm -p 8000:8000 --env-file .env ai-governance-rag:local
```

Omit `--env-file .env` if you do not have provider keys; the demo can still serve its evidence-only fallback.

Create a local cluster, load the image, and deploy:

```powershell
kind create cluster --name rag-local
docker build -t ai-governance-rag:local .
kind load docker-image ai-governance-rag:local --name rag-local
```

To pass provider keys to Kubernetes, create the Secret from the local `.env` file. Skip this step if you are not using live model APIs:

```powershell
kubectl create secret generic rag-api-keys --from-env-file=.env --dry-run=client -o yaml | kubectl apply -f -
```

Apply the manifests and open the demo:

```powershell
kubectl apply -f k8s/
kubectl rollout status deployment/rag-demo
kubectl port-forward service/rag-demo 8000:8000
```

Open `http://localhost:8000/`. The service is `ClusterIP` and is reachable locally through port-forwarding; it is not publicly exposed. The deployment includes startup, readiness, and liveness probes, resource requests/limits, and a non-root container. Remove the local cluster when finished:

```powershell
kind delete cluster --name rag-local
```

## Live demo

The deployed demo answers the GPU recommendation question using Groq and returns a retrieved passage citation:

![Live demo answering the GPU recommendation question](assets/gpu-question-demo.png)

For this no-recommendation answer, the displayed citation is related retrieved context, not direct proof that no GPU model is recommended.

## Notes

- The benchmark is intentionally frozen and treated as a unit test.
- The project avoids paid services or private-key handling inside chat transcripts.
- The retrieval logic in `retrieval_eval.py` remains the canonical source of truth for ranking behavior.

## Portfolio angle

This project is strong for a portfolio because it shows:
- retrieval over real-world governance documents
- evidence-grounded generation with citations
- benchmark-driven iteration instead of free-form prompting
- careful handling of weak cases and explicit evaluation rules

See [CASE_STUDY.md](CASE_STUDY.md) for a concise portfolio summary, results, and evaluation caveats.
