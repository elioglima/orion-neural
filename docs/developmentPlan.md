# Orion Neural — Plano de desenvolvimento (execução passo a passo)

Este arquivo é o **roteiro mestre** para implementarmos o projeto na ordem certa. A especificação de produto e arquitetura está em **`docs/README.md`** (visão ampla, fluxos, storage, roadmap) e **`docs/docs.md`** (detalhe da rede V1, dimensões, pipelines). Aqui consolidamos **fases**, **entregáveis**, **dependências** e **critérios de pronto** para você pedir cada etapa no chat conforme avançarmos.

**Âmbito por enquanto:** o **objetivo operacional** deste plano é **sempre local** — desenvolvimento na tua máquina e, quando existir, Docker/compose **só no host local**. Não tratamos cloud, deploy remoto, registry nem CI como requisito até decisão explícita em contrário.

**Execução V1 (LLM) end-to-end** — treino Python, `model.orion`, runtime Go: **`docs/runV1.md`**.

---

## Como usar este plano

1. Seguimos as fases na ordem sugerida **salvo** quando você explicitamente pedir pular ou reordenar.
2. Cada fase pode ser quebrada em vários PRs/commits pequenos; o importante é **não misturar** treino pesado com API antes do contrato de modelo estar estável.
3. Marque mentalmente (ou no Git) o que já estiver feito; ao retomar, citamos a fase (ex.: “Fase 4.2”).
4. **V1** prioriza: mini Transformer, CPU, `model.orion` criptografado, treino incremental conceitual, base para fallback learning — alinhado a `README.md` seção 22 e `docs.md` seção “Dimensões Base da V1”.

---

## Princípios fixos (extraídos da documentação)

- **Local primeiro:** entregáveis e critérios de pronto assumem **ambiente local**; integrações remotas ou de produção entram só quando o plano for explicitamente alargado.
- **Ordem de uso no produto:** Orion Engine →, se necessário, **Orion Neural** →, se necessário, GPT/Claude/Meta; respostas alimentam aprendizado (`README.md` §3).
- **Dataset:** JSONL mínimo `input`/`output`; formato rico opcional com `source`, `approved`, `tags`, `language` (`README.md` §6).
- **Fluxo de dados:** `pending/` → validação → `approved/` → treino → `trained/` (`README.md` §7).
- **Pipeline neural:** tokenização → embeddings → posição → attention → FFN → projeção ao vocabulário → próximo token (`docs.md` / `README.md` §8).
- **Artefato:** `model.orion` com header público (magic `ORION`, versão, ids, checksum, AES-256) e payload protegido (`README.md` §11; `docs.md` seção correspondente).
- **Promoção:** training → candidate → benchmark → staging → janela de estabilidade → active (`README.md` §14).

---

## Mapa do repositório (alvo)

| Área | Pasta | Responsabilidade |
|------|--------|------------------|
| Core neural | `neural-core/` | Python, PyTorch, tokenizer, modelo, treino, inferência, serialização (lado Python) |
| Runtime | `neural-runtime/` | Go, API, carregamento do modelo, jobs, integração |
| Dados e artefatos | `storage/` | datasets, modelos, vocab, configs |
| Infra local | `docker/` | Opcional: imagens para treino/inferência **no host local** |
| Documentação | `docs/` | README, docs técnicos, **este plano** |

---

# Fase 0 — Fundação do repositório e ambientes

**Objetivo:** qualquer desenvolvedor reproduz o setup sem adivinhar caminhos.

| # | Entregável | Notas |
|---|------------|--------|
| 0.1 | Estrutura de pastas alinhada a `README.md` §5 | Já existe baseline; ajustar se o código Python for concentrado só em `neural-core/`. |
| 0.2 | Ambiente Python dedicado ao core | Recomendado: venv em `neural-core/` (ex.: `neural-core/pyvenv` ou `.venv`), Python alinhado ao time (ex. 3.13+). |
| 0.3 | Módulo Go em `neural-runtime/` | `go.mod` com caminho de módulo definitivo (organização Git real). |
| 0.4 | Política de segredos | Nunca commitar chaves de criptografia de modelo; `.gitignore` cobre `.env` e binários (`*.orion`, checkpoints). |
| 0.5 | Contrato de versão do formato `model.orion` | **`docs/modelOrionContract.md`** — `format_version: 1`, header público, payload AES-256, changelog; alinhado a `docs.md` / `README.md`. |

**Pronto quando:** pastas e tooling básicos documentados implicitamente pelo repo; time sabe onde fica Python vs Go.

---

# Fase 1 — Contratos de dados e configuração

**Objetivo:** treino e runtime concordam sobre o que é “um exemplo” e “config do modelo”.

| # | Entregável | Notas |
|---|------------|--------|
| 1.1 | Schema do JSONL mínimo e estendido | `storage/configs/datasetRecord.schema.json` + `orion_neural.validation.datasetRecord.parseDatasetRecord` — `README.md` §6. |
| 1.2 | Localização e convenções de paths | `storage/configs/modelConfigV1.json` → `paths` e `vocabPersistence`; `orion_neural.validation.storagePaths`. |
| 1.3 | Arquivo de config do modelo V1 (single source of truth) | `storage/configs/modelConfigV1.json` + `loadModelConfig` — dimensões `docs.md` (V1). |
| 1.4 | Vocabulário | IDs especiais e `firstUserTokenId` em `modelConfigV1.json`; arquivo `vocabulary.json` sob `storage/vocab/` (checkpoint pode embutir cópia na Fase 6). |
| 1.5 | Split train/val (opcional na V1) | `trainValSplit` + `trainingSplit` em `modelConfigV1.json` (`trainRatio`, `seed`). |

**Pronto quando:** um loader Python lê JSONL aprovado e monta batches sem ambiguidade; config serializável (JSON/YAML) vive em `storage/configs/` ou equivalente.

**Implementação:** `orion_neural.validation`, `storage/configs/modelConfigV1.json`, `storage/configs/datasetRecord.schema.json`.

---

# Fase 2 — Tokenização (`neural-core/orion_neural/tokenizer/`)

**Objetivo:** texto ↔ IDs determinísticos, reprodutíveis entre treino e inferência.

| # | Entregável | Notas |
|---|------------|--------|
| 2.1 | Escolha da estratégia V1 | Character-level, word-level simples, ou subword mínimo — trade-off: simplicidade vs generalização. |
| 2.2 | Builder de vocabulário a partir de `approved/` | Frequência, limite `vocab_size`, tokens especiais. |
| 2.3 | `encode` / `decode` | Compatíveis com `max_positions` (truncamento e política clara). |
| 2.4 | Testes de consistência | Mesma string → mesmos IDs após salvar/recarregar vocabulário. |

**Pronto quando:** pipeline de treino pode chamar tokenizer sem lógica duplicada no meio do modelo.

**Depende de:** Fase 1.

**Implementação:** `orion_neural.tokenizer` (`miniTokenizer.py`, `vocabularyBuilder.py`), vocabulário em `storage/vocab/vocabulary.json`.

---

# Fase 3 — Núcleo do modelo (`neural-core/orion_neural/transformer/`)

**Objetivo:** implementar o mini Transformer autoregressivo descrito em `docs.md` (uma camada ou o mínimo necessário para V1).

| # | Entregável | Notas |
|---|------------|--------|
| 3.1 | Token + position embeddings | Soma ou concatenação — alinhado a `docs.md` “Input Vector”. |
| 3.2 | Attention (Q/K/V, scores, softmax, soma ponderada) | Dimensões `docs.md` §“Dimensões Base da V1” e tensores §“Tensores de Execução”. |
| 3.3 | FFN | Duas lineares + ativação — `ffn_hidden_dim=16` na config base. |
| 3.4 | Projeção ao vocabulário | Saída logits por token no vocabulário. |
| 3.5 | Máscara causal | Garantir autoregressão (não “vazar” tokens futuros). |
| 3.6 | Forward único bem definido | Entrada: batch de IDs; saída: logits do próximo token (ou sequência de logits conforme estratégia de treino). |

**Pronto quando:** forward pass roda em CPU com a config V1 sem erros de shape; números estáveis (sem NaN) em entrada pequena sintética.

**Depende de:** Fases 1–2.

**Implementação:** `orion_neural.transformer.miniTransformer` (`MiniTransformerLM`, bloco causal com máscara explícita).

---

# Fase 4 — Treinamento (`neural-core/orion_neural/training/`)

**Objetivo:** loop supervisionado “próximo token” alinhado a `README.md` §9 e `docs.md` §“Pipeline de Treinamento”.

| # | Entregável | Notas |
|---|------------|--------|
| 4.1 | Montagem de sequências | Concatenar `input` e `output` com delimitadores ou formato único acordado na Fase 1. |
| 4.2 | Loss | Cross-entropy sobre próximo token (shift de labels). |
| 4.3 | Otimizador e learning rate | Adequados a CPU e modelo pequeno. |
| 4.4 | Checkpoints | Salvar em `storage/models/training/run_YYYY_MM_DD/` — `README.md` §13. |
| 4.5 | Métricas mínimas | Loss por step/epoch; opcional perplexidade; `metrics.json`. |
| 4.6 | Seed e reprodutibilidade | Documentar limites (PyTorch determinístico parcial em CPU). |

**Pronto quando:** treino completo em dataset pequeno gera checkpoint utilizável pela Fase 5.

**Depende de:** Fase 3.

**Implementação:** `orion_neural.training` (`sequenceCollator`, `trainLoop`, `runTraining.py`), runs em `storage/models/training/run_*` com `checkpoint.pt`, `metrics.json`, snapshot de config.

---

# Fase 5 — Inferência e geração (`neural-core/orion_neural/inference/`)

**Objetivo:** produzir texto a partir de prompt usando o mesmo modelo e tokenizer.

| # | Entregável | Notas |
|---|------------|--------|
| 5.1 | Geração token a token | Greedy ou top-k simples na V1. |
| 5.2 | Critérios de parada | `EOS`, comprimento máximo, timeout. |
| 5.3 | API Python interna | Ex.: `generate(prompt: str) -> str` para reuso pelo runtime depois. |

**Pronto quando:** checkpoint da Fase 4 gera respostas coerentes no domínio do dataset toy (ainda que simples).

**Depende de:** Fase 4.

**Implementação:** `orion_neural.inference` (`textGenerator.py`, `runGenerate.py`), geração greedy com `trainingHyperparams.inferenceMaxNewTokens`.

---

# Fase 6 — Serialização e segurança (`neural-core/orion_neural/serialization/` + validação)

**Objetivo:** arquivo `model.orion` conforme `README.md` §10–12 e `docs.md` (header + payload).

| # | Entregável | Notas |
|---|------------|--------|
| 6.1 | Formato binário claro (interno) | Layout versionado: config, vocabulário, pesos — antes ou depois da criptografia. |
| 6.2 | Header público | magic `ORION`, `version`, `model_id`, `created_at`, `checksum`, indicação AES-256. |
| 6.3 | Criptografia AES-256 do payload | Chave fora do repo; fluxo de load no runtime valida checksum antes de decrypt. |
| 6.4 | Compressão (se na V1) | Opcional; se adiar, documentar como “V1.1”. |
| 6.5 | Validação pós-load | Testar que pesos carregados batem com forward de referência (`neural-core/orion_neural/validation/`). |

**Pronto quando:** fluxo **exportar** (Python) e **importar** (Python primeiro; Go na Fase 7) reproduz mesma inferência byte-a-byte de pesos.

**Depende de:** Fases 3–5.

**Implementação:** `orion_neural.serialization` (`orionHeader`, `orionCrypto` AES-256-GCM, `orionPayload`, `orionArchive`, `orionWeightVerify`), CLIs `runExportOrion` / `runLoadOrion`; contrato binário em `docs/modelOrionContract.md` §Layout binário V1.

---

# Fase 7 — Runtime Go (`neural-runtime/`)

**Objetivo:** serviço que carrega `model.orion`, descriptografa, expõe API — `README.md` §10 pipeline de inferência e §4 stack.

| # | Entregável | Notas |
|---|------------|--------|
| 7.1 | Loader do arquivo | Parse header, verify checksum, decrypt payload — `README.md` “Runtime Load”. |
| 7.2 | Representação dos pesos em memória | Opções: tensores em Cgo, ONNX, ou bridge acordado; decisão arquitetural explícita. |
| 7.3 | API HTTP | Gin ou Fiber (`README.md` §4); endpoints mínimos: health, `POST /v1/complete` (ou nome alinhado ao Orion Engine). |
| 7.4 | Router e timeouts | Integração futura com “Orion tenta primeiro” fica no Engine; aqui contrato estável. |
| 7.5 | Configuração de chave | Via variável de ambiente ou secret manager — **sem** commit de material de chave. |

**Pronto quando:** runtime Go responde com latência medida em ambiente local usando `active/model.orion` de teste.

**Depende de:** Fase 6 (formato estável). Pode avançar em paralelo com **stub** de loader se o binário ainda não existir, mas o plano recomenda fechar 6 antes de “terminar” 7.

**Implementação:** `neural-runtime/cmd/orionruntime`, `internal/orionformat` (loader + GCM), `internal/model` (pesos em memória como tensores float32 densos, inferência em Go puro), `internal/api` (Gin: `/health`, `POST /v1/complete`), chave `ORION_MODEL_AES_KEY`, caminho `ORION_MODEL_PATH` ou `-model`. Ver **`neural-runtime/README.md`**.

---

# Fase 8 — Jobs, promotion e ciclo de vida do modelo

**Objetivo:** espelhar `README.md` §14–15 e `docs.md` training runs / promotion.

| # | Entregável | Notas |
|---|------------|--------|
| 8.1 | Estrutura de `run_YYYY_MM_DD` | Checkpoints, `metrics.json`, candidato final. |
| 8.2 | Transições candidate → staging → active | Manual ou script; política de rollback (`README.md` §19). |
| 8.3 | Benchmark mínimo | Conjunto fixo de prompts + métricas (latência, qualidade proxy). |
| 8.4 | Job de treino incremental (esqueleto) | Seleção de `approved/`, replay parcial — `README.md` §16; `docs.md` §“Incremental Learning”. |

**Pronto quando:** existe um caminho documentado e repetível de “treinei → candidate → staging → active”.

**Depende de:** Fases 4–6; integra com 7 quando houver deploy.

---

# Fase 9 — Fallback learning e validação de conteúdo

**Objetivo:** preparar terreno para respostas externas entrarem no pipeline com governança (`README.md` §17–18).

| # | Entregável | Notas |
|---|------------|--------|
| 9.1 | Fila ou arquivo de candidatos | Origem: fallback GPT/Claude/Meta (fora deste repo ou adaptador). |
| 9.2 | Camada de validação | Regras: vazio, idioma, segurança, coerência mínima; human review opcional. |
| 9.3 | Promoção para `pending/` ou `approved/` | Conforme decisão de produto; respeitar `README.md` §7. |

**Pronto quando:** um exemplo sintético percorre o fluxo até `approved/` sem passos manuais não definidos.

**Depende de:** Fase 1 (schema); pode ser posterior ao primeiro modelo útil (Fase 5+).

---

# Fase 10 — Observabilidade e métricas de produto

**Objetivo:** instrumentar o que `README.md` §21 lista.

| # | Entregável | Notas |
|---|------------|--------|
| 10.1 | Fallback rate | Contagem de chamadas Neural vs externas. |
| 10.2 | Latência de inferência | Histograma simples no runtime. |
| 10.3 | Métricas de treino | Throughput, loss final, comparar runs. |
| 10.4 | Model drift (V1 leve) | Proxy: mudança de loss em holdout ou shift de distribuição de tokens. |

**Pronto quando:** dashboards ou logs estruturados permitem responder “o Neural está melhorando?” com dados.

---

# Fase 11 — Docker e reprodutibilidade de ambiente (escopo local)

**Objetivo:** `docker/` para builds previsíveis na **máquina de desenvolvimento** (`README.md` §5). **Fora de escopo nesta fase:** pipelines de CI/CD, registry remoto e deploy — só o que for útil para correr treino/runtime de forma repetível **localmente**.

| # | Entregável | Notas |
|---|------------|--------|
| 11.1 | Imagem de treino | Python + dependências fixadas (requirements/poetry — decisão do time). |
| 11.2 | Imagem de runtime | Go + bibliotecas crypto necessárias. |
| 11.3 | Compose opcional | Subir API + volume `storage/` no host (dev local). |

**Pronto quando:** `docker build` / `docker compose` e um smoke test documentado funcionam numa máquina limpa **local**; quem quiser CI reutiliza as mesmas imagens mais tarde, sem ser requisito desta etapa.

---

# Backlog pós-V1 (roadmap `README.md` §22)

- **V2:** GPU, Transformer mais profundo, quantização, otimização.
- **V3:** LoRA/adapters, fine-tuning por cliente, treino distribuído, sync na nuvem.

Cada item só entra no plano ativo depois de fechar **export/import** estável (Fase 6) e **API** mínima (Fase 7).

---

## Ordem sugerida resumida (para pedidos no chat)

1. Fase 0 → 1 → 2 → 3 → 4 → 5 (núcleo Python end-to-end).  
2. Fase 6 (empacotar e proteger o modelo).  
3. Fase 7 (Go consome `model.orion`).  
4. Fases 8–10 (operação e aprendizado contínuo).  
5. Fase 11 (Docker) **deve ser feita** e pode iniciar após Fase 4 ou em paralelo; **âmbito apenas local** (reprodutibilidade no dev), sem obrigação de CI neste passo.

---

## Referências cruzadas

| Tema | Onde aprofundar |
|------|------------------|
| Estrutura de pastas, dataset, lifecycle, roadmap | `docs/README.md` |
| Dimensões V1, tensores, pipeline neural detalhado | `docs/docs.md` |
| Este roteiro | `docs/developmentPlan.md` |

Quando você disser qual fase ou sub-item quer atacar (ex.: “Fase 2.3”), usamos este arquivo como âncora e implementamos só o necessário naquele passo.
