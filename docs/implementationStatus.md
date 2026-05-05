# Orion Neural — O que já foi implementado

Este ficheiro regista **entregas concretas** já existentes no repositório (código, configs, CLIs, contratos). Deve ser **atualizado** sempre que uma fase ou funcionalidade relevante for concluída. O plano macro continua em **`developmentPlan.md`**.

---

## Fase 0 — Fundação do repositório e ambientes

- Estrutura de pastas (`neural-core/`, `neural-runtime/`, `storage/`, `docker/`, `docs/`).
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
- Dataset de exemplo: **`storage/datasets/approved/toyDataset.jsonl`**.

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
- **`runTraining.py`**: treino com AdamW, clip de gradiente, métricas, snapshot de config por run.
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

## Ainda não implementado (referência rápida)

| Fase / tema | Estado |
|-------------|--------|
| Fase 7 — Runtime Go (API, loader de `.orion`, integração Orion Engine) | Só `go.mod` inicial |
| Fases 8–11 | Jobs, promotion, fallback learning, métricas de produto, Docker — ver **`developmentPlan.md`** |
| Compressão opcional / assinatura assimétrica no `.orion` | Não feito |

---

## Documentação associada

| Documento | Conteúdo |
|-----------|----------|
| **`developmentPlan.md`** | Roteiro por fases e critérios de pronto |
| **`README.md`** (em `docs/`) | Visão de produto e arquitetura |
| **`docs.md`** | Pipeline e dimensões V1 |
| **`modelOrionContract.md`** | Contrato e layout do ficheiro `model.orion` |

---

*Última atualização do registo: alinhada à conclusão da Fase 6 no núcleo Python; atualizar este ficheiro ao fechar novas fases.*
