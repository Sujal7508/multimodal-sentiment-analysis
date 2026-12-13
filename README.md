# Multimodal Sentiment Analysis

A full-stack system that predicts sentiment from **text, face images and speech audio**, fuses
the predictions with a **LangGraph** pipeline, explains the result with a **LangChain RAG** chain,
and stores every prediction in **PostgreSQL**. It is served by **FastAPI**, has a **React + TypeScript**
UI, and is containerised with **Docker**, deployed to **AWS EKS (Kubernetes)** through **GitHub Actions**.

```
             ┌────────────── React + TS (Vite, nginx) ──────────────┐
             │   text / image / audio upload · results · history    │
             └──────────────────────────┬───────────────────────────┘
                                        │ REST (/api/v1)
┌───────────────────────────────── FastAPI ─────────────────────────────────┐
│  LangGraph:  START → route → [text] → [image] → [audio] → fuse → explain  │
│                     │  DistilRoBERTa   ViT-FER   wav2vec2-ER   late     │ │
│                     │  emotion clf     face clf  speech clf    fusion   │ │
│                                                     LangChain RAG (FAISS) │
└───────────────┬──────────────────────────────┬────────────────────────────┘
          PostgreSQL (predictions)        S3 (raw uploads)
```

## Background
Built on the *Multimodal Sentiment Analysis* project (Python → ML → deep learning → NLP → CNNs →
transformers), which covered:
- **CNN facial-emotion detection** on FER-2013 → `backend/training/train_cnn.py`
- **Fine-tuning BERT for multi-class sentiment on Twitter data** → `backend/training/finetune_text.py`
- **Multimodal sentiment analysis using transformers** (final assignment): BERT + ViT + wav2vec2 encoders
  fused by a cross-modal Transformer on MELD → `backend/training/train_multimodal.py`

I then extended it into a production-style system using the tools below.

## Skills used

| Skill | Where |
|---|---|
| Advanced Git / GitHub | `CONTRIBUTING.md` (branching, conventional commits, rebase, bisect), PR + issue templates, CODEOWNERS, Dependabot, pre-commit |
| Pytest | `backend/tests` — fixtures, parametrize, TestClient, coverage; mock model backend |
| Docker | Multi-stage `backend/Dockerfile`, `frontend/Dockerfile` (nginx), `docker-compose.yml` |
| FastAPI | `backend/app` — routers, Pydantic schemas, dependency injection, file uploads, health/readiness probes |
| PostgreSQL | SQLAlchemy 2.0 models, CRUD, aggregate stats query (`app/crud.py`) |
| JavaScript / TypeScript / React | `frontend/src` — typed API client, hooks, components |
| REST APIs + Postman | `/api/v1/*`, `postman/` collection with test scripts (run with Newman in CI) |
| GitHub Actions | `ci.yml` (path filters, matrix, Postgres service, e2e, evals), `cd.yml` (OIDC → ECR → EKS, rollback), `release.yml` |
| Playwright | `frontend/e2e` — cross-browser, file upload, network mocking |
| LangChain + LangGraph | `app/agents/graph.py` (state graph, conditional routing), `app/agents/rag.py` (LCEL RAG) |
| RAGAS + DeepEval | `backend/evals` — faithfulness, relevancy, context precision/recall, hallucination, G-Eval |
| AWS | `infra/aws` Terraform — VPC, EKS, ECR, S3, IRSA, GitHub OIDC role |
| Kubernetes | `k8s/` — Deployments, StatefulSet, HPA, Ingress (ALB), ConfigMap/Secret, Kustomize |

## Models
- **Text**: transformer emotion classifier (`j-hartmann/emotion-english-distilroberta-base`); fine-tuning script for BERT on Twitter emotion data in `training/finetune_text.py`.
- **Image**: facial expression classifier (`trpakov/vit-face-expression`); custom CNN on FER-2013 in `training/train_cnn.py`.
- **Audio**: `superb/wav2vec2-base-superb-er` speech emotion recognition.
- **Multimodal transformer** (training): frozen BERT/ViT/wav2vec2 token embeddings + modality embeddings → [CLS] + 2-layer Transformer encoder → classifier.
- Emotions are mapped to positive / negative / neutral, then combined with **weighted late fusion** (text 0.5, image 0.3, audio 0.2, renormalised over the inputs present).

## Run locally
```bash
docker compose up --build            # UI: http://localhost:3000  API docs: http://localhost:8000/docs
MODEL_BACKEND=mock docker compose up # no model downloads
```

Backend only:
```bash
cd backend && pip install -r requirements-dev.txt
MODEL_BACKEND=mock pytest
uvicorn app.main:app --reload
```

Frontend:
```bash
cd frontend && npm install && npm run dev
npx playwright test
```

LLM evaluations (need `OPENAI_API_KEY`):
```bash
cd backend
deepeval test run evals/test_deepeval.py
python -m evals.ragas_eval
```

## API
| Method | Path | Description |
|---|---|---|
| POST | `/api/v1/predict/text` | JSON `{text}` |
| POST | `/api/v1/predict/multimodal` | form-data `text`, `image`, `audio`, `explain` |
| GET | `/api/v1/predictions?label=&limit=&offset=` | history |
| GET | `/api/v1/predictions/stats` | counts by label |
| GET/DELETE | `/api/v1/predictions/{id}` | one prediction |
| GET | `/healthz`, `/readyz` | K8s probes |

## Deploy to AWS
```bash
cd infra/aws && terraform init && terraform apply -var github_repo=<owner>/<repo>
```
Add the output `github_actions_role_arn` as repo secret `AWS_DEPLOY_ROLE_ARN`; pushing to `main` builds, pushes to ECR and rolls out to EKS.
