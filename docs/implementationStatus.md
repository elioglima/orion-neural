# Orion Neural — O que já foi implementado

Este ficheiro regista **entregas concretas** já existentes no repositório (código, configs, CLIs, contratos). Deve ser **atualizado** sempre que uma fase ou funcionalidade relevante for concluída. O plano macro continua em **`developmentPlan.md`**.

Para **correr a V1 local** (treinar, binário, Go) sem percorrer todas as fases aqui: **`docs/runV1.md`**. **Ordem dos passos:** **`docs/trainOrder.md`**. Na raiz do repo, **`package.json`** expõe atalhos (`npm run train`, `npm run train:auto`, `npm run export:orion`, `npm run start`, etc.); **`scripts/trainFromPendingOrDefault.sh`** é usado por `train:auto`.

---

## Fase 0 — Fundação do repositório e ambientes

- Estrutura de pastas: `neural-core/orion_neural/`, `neural-runtime/cmd/` + `internal/`, `storage/`, `docker/`, `docs/` (sem pastas placeholder vazias ao nível de `neural-core/` ou `neural-runtime/`).
- Ambiente Python em **`neural-core/pyvenv`**; dependências em **`neural-core/pyproject.toml`** e **`neural-core/requirements.txt`** (pacote instalável `pip install -e .`).
- Módulo Go base: **`neural-runtime/go.mod`**.
- **`.gitignore`** ajustado ao projeto (artefatos de modelo, treino, venv, segredos, etc.).
- Contrato lógico inicial do artefato: **`docs/modelOrionContract.md`** (evolução com layout binário na Fase 6).
- **`LICENSE`** (PolyForm Noncommercial) e **`.env.example`** com `ORION_MODEL_AES_KEY`.

---

## Fase 1 — Contratos de dados e configuração

- **`storage/configs/modelConfigV1.json`** — hiperparâmetros V1, paths de `storage/`, tokens especiais, `trainingHyperparams`, etc.
- **`storage/configs/datasetRecord.schema.json`** — JSON Schema das linhas JSONL.
- Pacote **`orion_neural.validation`**: `DatasetRecord`, `parseDatasetRecord`, loaders (`loadApprovedDataset`, `iterDatasetRecords`, `batchRecords`, `trainValSplit`), `loadModelConfig`, `findRepoRoot`, `resolvePath`.
- Dataset de exemplo: **`storage/datasets/approved/toyDataset.jsonl`**, **`approved/testTrainingMass.jsonl`**, **`pending/pendingTrainMass.jsonl`**, **`pending/subjectMass*.jsonl`** (58 ficheiros na raiz de `pending/`, sem subpastas; gerador **`scripts/buildSubjectMassPending.py`** / `npm run build:subjectMass`). Loader de `pending` usa só **`*.jsonl` na raiz**; promote move para `approved/` com o mesmo basename (conflito → sufixo de data).

---

## Fase 2 — Tokenização

- **`orion_neural.tokenizer`**: `splitTextToTokens`, `MiniTokenizer` (`encode`, `decode`, `buildConversationIds`, `save`/`load`, `loadFromJsonBytes`).
- **`vocabularyBuilder`**: `buildMiniTokenizerFromRecords`, `saveTokenizer`.
- Vocabulário gerado em **`storage/vocab/vocabulary.json`** (produzido pelo treino).

---

## Fase 3 — Núcleo do modelo (mini Transformer V1)

- **`orion_neural.transformer.miniTransformer`**: `TransformerBlock` (LayerNorm, `MultiheadAttention` com máscara causal, FFN), `MiniTransformerLM` (embeddings de token e posição, `lm_head`).

---

## Fase 4 — Treinamento

- **`orion_neural.training`**: `recordsToTrainingSequences`, `padBatch`, `truncateSequences`, `forwardLanguageModelLoss`, `evaluateLoss`, `trainMiniLm`.
- **`runTraining.py`**: treino com AdamW, clip de gradiente, métricas, snapshot de config por run; **`--from-pending`** (todos os `*.jsonl` em `storage/datasets/pending/`) e **`--promote-pending`** (mover esses ficheiros para `approved/` após sucesso).
- **`datasetLoader`**: `loadPendingDatasetRecords`, `movePendingJsonlToApproved`; split treino/val robusto para listas com um só exemplo.
- Artefatos por run: **`storage/models/training/run_<timestamp>/`** (`checkpoint.pt`, `metrics.json`, `modelConfigV1.snapshot.json`).

---

## Fase 5 — Inferência

- **`orion_neural.inference.textGenerator`**: `generateGreedy`.
- **`runGenerate.py`**: CLI sobre `checkpoint.pt` + config/vocab na raiz do repo.

---

## Fase 6 — Serialização e proteção (`model.orion`)

- **`orion_neural.serialization`**: header binário, payload `ORPY01` (config JSON + vocab JSON + tensores float32), **AES-256-GCM**, SHA-256 do ciphertext no header.
- Módulos: `orionCrypto`, `orionHeader`, `orionPayload`, `orionArchive`, `orionWeightVerify`.
- CLIs: **`runExportOrion`**, **`runLoadOrion`** (inclui `--verify-checkpoint` e geração com `--prompt`).
- Formato documentado em **`docs/modelOrionContract.md`** (secção layout binário V1).
- Dependência **`cryptography`** no `pyproject.toml`.

---

## Fase 7 — Runtime Go (`model.orion`)

- **`neural-runtime/cmd/orionruntime`**: binário HTTP com timeouts no servidor.
- **Loader:** `internal/orionformat` — header V1, SHA-256 do blob cifrado, **AES-256-GCM** (`crypto/aes` + `cipher.NewGCM`), parse do payload `ORPY01` (config JSON, vocab JSON, tensores float32).
- **Pesos em memória:** mapa nome → tensor denso `[]float32` (sem CGO); forward espelha `MiniTransformerLM` V1.
- **Tokenizer Go:** regex Unicode próxima do Python; decode com tokens especiais e `__unused_`.
- **API Gin:** `GET /health`, `POST /v1/complete` com `{"prompt":"..."}`.
- **Ambiente:** `ORION_MODEL_AES_KEY` (obrigatório), `ORION_MODEL_PATH` ou flag `-model`.
- Instruções: **`neural-runtime/README.md`**.

---

## Ainda não implementado (referência rápida)

| Fase / tema | Estado |
|-------------|--------|
| Fase 7 — Integração Orion Engine (roteamento “Engine primeiro”) | Fora deste repo; API local pronta |
| Fases 8–11 | Jobs, promotion, fallback learning, métricas de produto, Docker — ver **`developmentPlan.md`** |
| Compressão opcional / assinatura assimétrica no `.orion` | Não feito |

---

## Documentação associada

| Documento | Conteúdo |
|-----------|----------|
| **`developmentPlan.md`** | Roteiro por fases e critérios de pronto |
| **`runV1.md`** | Treino, `model.orion` e runtime Go num só fluxo local |
| **`README.md`** (em `docs/`) | Visão de produto e arquitetura |
| **`docs.md`** | Pipeline e dimensões V1 |
| **`modelOrionContract.md`** | Contrato e layout do ficheiro `model.orion` |
| **`neural-runtime/README.md`** | Compilar, variáveis de ambiente, API HTTP do runtime Go |

---

*Última atualização do registo: inclui Fase 7 (runtime Go); atualizar ao fechar novas fases.*
