# Orion Neural — Correr a V1 local (LLM end-to-end)

Este guia concentra-se **só na V1 da LLM**: treinar em Python, inferir a partir de `checkpoint.pt`, **ler/escrever o binário** `model.orion` e **servir inferência** com o runtime Go. Âmbito **local**; não cobre Fases 8–10 (promotion, fallback learning, métricas de produto).

## Pré-requisitos

- Python **3.13+** (recomendado), venv em `neural-core/pyvenv`.
- Go **1.22+** (`neural-runtime/go.mod`).
- Na raiz do repositório (pastas `neural-core/`, `neural-runtime/`, `storage/` intactas).

## 1. Instalar

Na **raiz** do repo:

```bash
npm run install:all
```

Ou manualmente: `neural-core/README.md` (venv + `pip install -r requirements.txt`) e `cd neural-runtime && go mod download`.

## 2. Treinar (gera vocabulário + checkpoint)

Na raiz:

```bash
npm run train
```

Ou, dentro de `neural-core/` com venv ativo:

```bash
python -m orion_neural.training.runTraining --dataset toyDataset.jsonl
```

Saída típica: `storage/models/training/run_<stamp>/checkpoint.pt`, `metrics.json`, snapshot de config. O vocabulário atualiza em `storage/vocab/vocabulary.json`.

Para treinos rápidos de teste:

```bash
npm run train -- --epochs 3
```

## 3. Inferência a partir do checkpoint (Python)

Substitui `run_<stamp>` pela pasta criada no passo anterior:

```bash
cd neural-core
source pyvenv/bin/activate
python -m orion_neural.inference.runGenerate \
  --checkpoint ../storage/models/training/run_<stamp>/checkpoint.pt \
  --prompt "Olá"
```

## 4. Binário `model.orion` (export e leitura)

A chave **não** vai para o Git. Gera uma (hex 64 caracteres) e exporta:

```bash
export ORION_MODEL_AES_KEY=$(python3 -c "import secrets; print(secrets.token_hex(32))")
cd neural-core
python -m orion_neural.serialization.runExportOrion \
  --checkpoint ../storage/models/training/run_<stamp>/checkpoint.pt \
  --output ../storage/models/active/model.orion
```

**Ler/validar** o ficheiro em Python (mesma chave):

```bash
python -m orion_neural.serialization.runLoadOrion \
  --orion ../storage/models/active/model.orion \
  --verify-checkpoint ../storage/models/training/run_<stamp>/checkpoint.pt
```

Contrato do layout: **`docs/modelOrionContract.md`**.

## 5. Runtime Go (lê o binário e expõe API)

A **mesma** `ORION_MODEL_AES_KEY` do export. Na raiz:

```bash
export ORION_MODEL_AES_KEY="<a mesma chave>"
npm run start
```

Por defeito o script usa `-model ../storage/models/active/model.orion` a partir de `neural-runtime/`.

- `GET /health` — estado e `modelId`.
- `POST /v1/complete` — corpo `{"prompt":"..."}` → `{"text":"..."}`.

Exemplo:

```bash
curl -s http://127.0.0.1:8080/health
curl -s -X POST http://127.0.0.1:8080/v1/complete \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Olá"}'
```

Detalhe: **`neural-runtime/README.md`**.

## 6. Cadeia mínima (copiar/colar)

Troca `RUN_DIR` pelo `run_*` mais recente em `storage/models/training/`.

```bash
export ORION_MODEL_AES_KEY=$(python3 -c "import secrets; print(secrets.token_hex(32))")
npm run train -- --epochs 3
RUN_DIR=$(ls -td storage/models/training/run_* | head -1)
cd neural-core && source pyvenv/bin/activate
python -m orion_neural.serialization.runExportOrion \
  --checkpoint "../${RUN_DIR}/checkpoint.pt" \
  --output ../storage/models/active/model.orion
cd ../neural-runtime
go run ./cmd/orionruntime -addr :8080 -model ../storage/models/active/model.orion
```

Noutro terminal, com a mesma variável `ORION_MODEL_AES_KEY` exportada no processo do servidor (já está no shell onde correu `go run`), testa com `curl` como acima.

## O que fica fora deste guia

- **Docker** (Fase 11): pasta `docker/` ainda sem imagens — ver `developmentPlan.md`.
- **Promotion / jobs / fallback / observabilidade** (Fases 8–10): ver `developmentPlan.md` e `docs/implementationStatus.md`.

Registo do que já está implementado no código: **`docs/implementationStatus.md`**.
