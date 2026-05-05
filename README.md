# Orion Neural

## Resumo do projeto

**Orion Neural** é a LLM proprietária do ecossistema **Orion**: um modelo neural **incremental**, pensado para **execução local ou on‑premise**, com artefatos versionados (datasets, vocabulário, checkpoints) e evolução por fases até integração com o **Orion Engine** (resposta híbrida: regras / memória → modelo próprio → fallbacks externos, quando existirem).

Neste repositório vive o **núcleo em Python (PyTorch)** — tokenizer, mini Transformer (V1), treino e inferência —, a base do **runtime em Go** (`neural-runtime`), pastas de **`storage/`** e documentação adicional em **`docs/`**.

**Este README** funciona como **documentação de alto nível**: explica *o que* a IA faz em cada etapa, *como* encadear comandos no dia a dia e uma **errata** com erros frequentes. Detalhe de implementação continua em `docs/` e em `neural-core/README.md`.

**Código no GitHub:** [https://github.com/elioglima/orion-neural](https://github.com/elioglima/orion-neural)

---

## Índice

1. [Intenção e licença](#intenção)
2. [Como pensar o pipeline (da frase ao modelo)](#como-pensar-o-pipeline-da-frase-ao-modelo)
3. [Fases do projeto e o que cada uma significa](#fases-do-projeto-e-o-que-cada-uma-significa)
4. [Passo a passo: do zero ao `prompt`](#passo-a-passo-do-zero-ao-prompt)
5. [Pastas importantes em `storage/`](#pastas-importantes-em-storage)
6. [Comandos npm (orquestração na raiz)](#comandos-npm-orquestração-na-raiz)
7. [Variáveis de ambiente úteis](#variáveis-de-ambiente-úteis)
8. [Formato dos dados (JSONL)](#formato-dos-dados-jsonl)
9. [Errata — armadilhas e respostas “estranhas”](#errata--armadilhas-e-respostas-estranhas)
10. [Autoria, licença e documentação extra](#autoria-e-contacto)

---

## Intenção

- **Produto:** reduzir dependência de APIs externas, manter **controlo sobre dados e modelo**, e permitir **aprendizado supervisionado e incremental** ao longo do tempo.
- **Código aberto neste âmbito:** disponibilizar o projeto de forma **pública** para **estudo**, **aprendizagem** e **uso pessoal / não comercial**, alinhado com a licença (ver abaixo). **Uso comercial** não está autorizado pelos termos atuais — quem quiser utilização empresarial deve contactar a titular.

## Autoria e contacto

| | |
|--|--|
| **Titular do código** | **Neocoode** |
| **Autor** | **Elio Gonçalves de Lima** |
| **E-mail** | [elio.designer@hotmail.com](mailto:elio.designer@hotmail.com) |

## Licença

O repositório está sob a **[PolyForm Noncommercial License 1.0.0](LICENSE)** (texto integral e avisos legais no ficheiro **[`LICENSE`](LICENSE)**).

**Em resumo (não substitui o texto legal):** é permitido **estudo**, **aprendizagem**, **uso pessoal** e outros fins **não comerciais** previstos na licença (incluindo certos usos institucionais descritos no documento). **Uso comercial** não é permitido ao abrigo destes termos.

---

## Como pensar o pipeline (da frase ao modelo)

O núcleo V1 implementa um **modelo de linguagem causal** (tipo GPT em miniatura): aprende a prever o **próximo token** dado o contexto anterior. Não é, por si só, um motor de “base de dados de perguntas e respostas”; generaliza a partir dos padrões presentes nos dados.

Fluxo conceptual:

```text
Texto bruto (JSONL: input + output)
       │
       ▼
┌──────────────────┐
│ Tokenização      │  Corta em tokens (palavras e símbolos) com regras fixas.
│ (MiniTokenizer)  │  Mapeia cada token a um id inteiro (vocabulário).
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Sequências       │  Junta BOS/prompt/respostas conforme o collator de treino.
│ de treino        │  Trunca ao máximo de posições do config.
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ MiniTransformerLM│  Embeddings + blocos de atenção + cabeça LM.
│ (PyTorch)        │  Saída: logits sobre o vocabulário no passo seguinte.
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Treino           │  Cross-entropy no próximo token; AdamW; split train/val.
│                  │  Guarda checkpoint, métricas, snapshot de config e cópia do vocab da run.
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Inferência       │  Dado um prompt, gera tokens (greedy por defeito no CLI).
│                  │  Para no EOS ou no limite `inferenceMaxNewTokens`.
└──────────────────┘
```

**Vocabulário incremental:** em treinos com `--extend-vocab`, tokens novos encontrados nos dados são **acrescentados** ao fim do vocabulário; `vocab_size` cresce. O **warm start** (treino a partir de `pending/`) copia pesos de um checkpoint anterior e inicializa linhas novas do embedding / LM head ao acaso quando o vocabulário cresce.

**Base de conversas (`conversationDatabase.json`):** em `--from-pending`, pares (mensagem, resposta) são deduplicados por hash SHA-256 do texto normalizado (trim), para não inflar o treino com duplicados exactos.

---

## Fases do projeto e o que cada uma significa

| Fase | Nome (resumido) | O que é, em termos de aprendizagem |
|------|------------------|-------------------------------------|
| 0 | Contrato `model.orion` | Formato binário para distribuir modelo + config + vocab cifrado (AES). |
| 1 | Dataset + config V1 | Onde vivem os JSONL e o `modelConfigV1.json` (hiperparâmetros e caminhos). |
| 2 | Tokenizer + vocabulário | Como o texto vira números; ficheiro `storage/vocab/vocabulary.json`. |
| 3 | Mini Transformer | A rede que calcula probabilidades do próximo token. |
| 4 | Treino + checkpoints | Loop de optimização, `val_loss`, early stopping, melhor checkpoint por validação. |
| 5 | Inferência | `runGenerate` / `npm run prompt` — carregar pesos e gerar texto. |
| 6 | Serialização `.orion` | Empacotar checkpoint + config + vocab para o runtime. |
| 7 | Runtime Go | Serviço que lê `model.orion` e expõe API (ver `neural-runtime/README.md`). |

Plano detalhado: [`docs/developmentPlan.md`](docs/developmentPlan.md). Estado de implementação: [`docs/implementationStatus.md`](docs/implementationStatus.md).

---

## Passo a passo: do zero ao `prompt`

1. **Clonar** o repositório e garantir que `storage/` existe com configs mínimas.
2. **Instalar Python e Go (opcional para API):**
   ```bash
   npm run install:all
   ```
3. **Chave AES (para gerar `model.orion`):** copiar [`.env.example`](.env.example) para **`.env`** na raiz; definir `ORION_MODEL_AES_KEY` (hex 64 caracteres). Vários scripts carregam `.env` via `scripts/loadRepoDotenv.sh`.
4. **Colocar dados de treino** em `storage/datasets/pending/*.jsonl` (só ficheiros na **raiz** de `pending/`, sem subpastas) ou em `approved/` conforme o teu fluxo.
5. **Treinar** (exemplo mais usado no monorepo):
   ```bash
   npm run train:allAndVersion -- --epochs 80
   ```
   - Se `pending/` estiver **vazio**, o script pede `ORION_TRAIN_SYNC_APPROVED=1` para copiar `approved/` → `pending/` antes do treino, ou então coloca ficheiros em `pending/` manualmente.
6. **Versão activa:** `train:allAndVersion` tenta criar `storage/models/versions/vXXXX/`, exportar `model.orion` (se houver chave) e executar `model:active` na nova versão.
7. **Testar geração:**
   ```bash
   npm run prompt -- "Olá"
   ```
8. **Aprender o que o modelo está a fazer:** `runPrompt.sh` carrega `.env`; podes definir `ORION_INFER_VERBOSE=1` no `.env` para ver tokenização e passos greedy no stderr. Resumo pedagógico em português vem por defeito no stderr (`[prompt]`); calar: `ORION_PROMPT_LOG=0`.

Roteiro alternativo focado em V1: [`docs/runV1.md`](docs/runV1.md). Ordem sugerida treino/teste: [`docs/trainOrder.md`](docs/trainOrder.md).

---

## Pastas importantes em `storage/`

| Caminho | Função |
|---------|--------|
| `storage/configs/modelConfigV1.json` | Hiperparâmetros (epochs, batch, LR, `maxPositions`, dimensões do modelo, split train/val). |
| `storage/vocab/vocabulary.json` | Vocabulário global **atual** (actualizado no último treino). |
| `storage/datasets/pending/` | Dados novos a treinar (`.jsonl` na raiz). |
| `storage/datasets/approved/` | Dados já promovidos / estáveis. |
| `storage/database/conversationDatabase.json` | Dedupe persistente de pares (hash mensagem+resposta). |
| `storage/models/training/run_*` | Cada corrida: `checkpoint.pt`, `metrics.json`, `modelConfigV1.snapshot.json`, **`vocabulary.json` alinhado a essa run**. |
| `storage/models/versions/vXXXX/` | Artefactos versionados (cópia da run + `model.orion` se exportado). |
| `storage/models/active/` | `model.orion` em uso + `promptCheckpoint.txt` (caminho do `checkpoint.pt` para o CLI). |

---

## Comandos npm (orquestração na raiz)

**Chave AES:** ver secção passo a passo. O **`.env`** não deve ser commitado.

| Comando | Efeito |
|--------|--------|
| `npm run install:python` | Cria `neural-core/pyvenv` se faltar e instala dependências. |
| `npm run install:go` | `go mod download` em `neural-runtime/`. |
| `npm run install:all` | Ambos. |
| `npm run train` | Treino com `toyDataset.jsonl` em `approved/`. |
| `npm run train:testMass` | Treino com `testTrainingMass.jsonl`. |
| `npm run train:pending` | `--from-pending` (todos os `.jsonl` em `storage/datasets/pending/`). |
| `npm run train:pending:promote` | Como acima + move pendentes para `approved/` no fim. |
| `npm run train:auto` | Se houver `.jsonl` em `pending/`, treina e promove; senão `toyDataset`. |
| `npm run train:autoAndVersion` | Como `train:auto` + bump de versão e fluxo de activação conforme scripts. |
| `npm run train:all` | Todos os `.jsonl` em **`approved/`** (`--from-approved-all`, `--extend-vocab`). **Sem** warm start automático do checkpoint activo. |
| `npm run train:allAndVersion` | Treina com **`--from-pending`** + **`--extend-vocab`** + dedupe na DB + **warm start** do melhor checkpoint (excepto `ORION_TRAIN_NO_WARM_START=1`) + promote opcional. Requer `.jsonl` em **`storage/datasets/pending/`** **ou** `ORION_TRAIN_SYNC_APPROVED=1` para copiar `approved/` → `pending/` primeiro. No fim: bump + `model:active` (se não `ORION_SKIP_VERSION_BUMP=1`). |
| `npm run export:conversationDb` | Exporta entradas únicas da DB para `storage/datasets/pending/conversationDatabaseExport.jsonl`. |
| `npm run model:active -- v0042` | Activa versão: copia `model.orion` para `active/` e actualiza `promptCheckpoint.txt`. |
| `npm run prompt -- "texto"` | Geração com checkpoint de `promptCheckpoint.txt` (ou envs abaixo). Carrega `.env`. |
| `npm run infer` | Wrapper para `runGenerate` (passar `--checkpoint` e `--prompt`). |
| `npm run infer:ola` | Teste rápido com prompt fixo. |
| `npm run export:orion` | Exporta `model.orion` (requer chave). |
| `npm run load:orion` | Valida / carrega `.orion`. |
| `npm run start` | Runtime Go com `active/model.orion`. |
| `npm run build:runtime` | Compila `neural-runtime/orionruntime`. |
| `npm run build:subjectMass` | Gera JSONL de massa de disciplinas em `pending/`. |
| `npm run reset:training` | Remove `storage/models/training/run_*`. |
| `npm run reset:artifacts-keep-vocab` | Reset parcial de artefactos (mantém vocabulário; ver script). |
| `npm run reset:venv` | Apaga `neural-core/pyvenv`. |

Comandos directos em Python: [`neural-core/README.md`](neural-core/README.md). Runtime Go: [`neural-runtime/README.md`](neural-runtime/README.md).

---

## Variáveis de ambiente úteis

| Variável | Onde / efeito |
|----------|----------------|
| `ORION_MODEL_AES_KEY` | Exportação `model.orion` e `setActiveModelVersion` quando só existe `checkpoint.pt`. |
| `ORION_TRAIN_SYNC_APPROVED=1` | `train:allAndVersion`: copia `approved/*.jsonl` para `pending/` antes de treinar. |
| `ORION_TRAIN_NO_WARM_START=1` | Treino a partir de `pending/` **sem** carregar pesos do checkpoint anterior. |
| `ORION_TRAIN_NO_PROMOTE=1` | `train:allAndVersion`: não move `pending/` → `approved/` após treino. |
| `ORION_SKIP_VERSION_BUMP=1` | Não cria nova pasta em `versions/` nem activa modelo. |
| `ORION_TRAIN_VERBOSE=1` ou `--verbose` | Logs extra no treino (amostras, paths, vocab). |
| `ORION_INFER_VERBOSE=1` | Passo a passo da geração (logits top-k) no stderr; pode ir no `.env` (o `runPrompt.sh` carrega `.env`). |
| `ORION_PROMPT_LOG=0` | Remove o resumo pedagógico `[prompt]` no stderr. |
| `ORION_CHECKPOINT=/caminho/checkpoint.pt` | Força checkpoint no `prompt`. |
| `ORION_PROMPT_USE_BEST_VALLOSS=1` | Usa a run de treino com menor `val_loss` em vez do marcador da versão activa. |

---

## Formato dos dados (JSONL)

Cada linha é um objeto JSON com campos de entrada e saída esperados pelo loader (por exemplo pares conversacionais). O loader aplica políticas de `approved` conforme `modelConfigV1.json` → `datasetLoader`. Para detalhe de schema e exemplos, ver ficheiros em `storage/datasets/approved/` e a documentação em `docs/`.

---

## Errata — armadilhas e respostas “estranhas”

1. **Caminho de `pending/`**  
   O projecto usa sempre **`storage/datasets/pending`**, não `datasets/pending` na raiz. O script `train:allAndVersion` imprime o caminho absoluto no início para evitar confusão.

2. **`train:all` vs `train:allAndVersion`**  
   - `train:all` → massa em **`approved/`**, sem warm start automático.  
   - `train:allAndVersion` → foco em **`pending/`** (com sync opcional), warm start, dedupe na DB, fluxo de versão activa.

3. **Desalinhamento vocab / checkpoint**  
   Se o `prompt` usar um `checkpoint.pt` antigo mas o `storage/vocab/vocabulary.json` global já cresceu noutro treino, o PyTorch pode acusar *size mismatch* no `embedding.weight`. **Solução:** `npm run model:active -- vXXXX` com a versão certa, ou usar o **`vocabulary.json` na mesma pasta** que o checkpoint (cada run e cada versão recente devem ter cópia alinhada). O `runGenerate` prefere esse ficheiro local quando existe.

4. **`pending/` vazio**  
   `train:allAndVersion` falha sem `.jsonl` em `pending/` **a menos que** uses `ORION_TRAIN_SYNC_APPROVED=1`.

5. **Qualidade das respostas**  
   O modelo V1 é **pequeno** (dimensões baixas no config); o treino é **modelagem de linguagem causal**, não garantia de respostas factuais. Greedy pode produzir frases fracas mesmo com dados bons. Aumentar capacidade no config, mais dados coerentes, e técnicas de decodificação (futuro: sampling) ajudam — dentro do que a arquitetura permite.

6. **Validação vs treino**  
   `train_loss` e `val_loss` muito diferentes podem indicar overfitting ou dados de validação mais difíceis; o treino guarda o checkpoint com **melhor `val_loss`** quando a validação existe.

7. **`.env` e `prompt`**  
   O `runPrompt.sh` carrega `loadRepoDotenv.sh`; variáveis como `ORION_INFER_VERBOSE=1` no `.env` aplicam-se ao `npm run prompt`.

---

## Estado actual (visão rápida)

| Área | Situação |
|------|-----------|
| Fundação repo, contrato `model.orion` | Fase 0 — `docs/modelOrionContract.md` |
| Dataset JSONL, config V1, loader, dedupe DB | Fase 1 + extensões — `orion_neural.validation`, `storage/database/` |
| Tokenizer + vocabulário incremental | Fase 2 — `orion_neural.tokenizer` |
| Mini Transformer (V1) | Fase 3 — `orion_neural.transformer` |
| Treino, warm start, early stopping, snapshot vocab na run | Fase 4 — `orion_neural.training` |
| Inferência + logs pedagógicos | Fase 5 — `orion_neural.inference` |
| Serialização `model.orion` | Fase 6 — `orion_neural.serialization` |
| Runtime Go | Fase 7 — `neural-runtime/` |

---

## Estrutura principal do repositório

```text
orionNeural/
├── neural-core/          # Python: pacote orion_neural
├── neural-runtime/       # Go: API e loader .orion
├── scripts/              # Bash: treino, prompt, versões, export DB, …
├── storage/              # configs, datasets, vocab, modelos, database
├── docs/                 # plano, contratos, ordem de treino, estado
├── data/                 # exemplos / massas fonte (quando existirem)
├── docker/
├── LICENSE
└── README.md             # este ficheiro
```

---

## Documentação adicional

- [`docs/implementationStatus.md`](docs/implementationStatus.md) — o que está implementado  
- [`docs/runV1.md`](docs/runV1.md) — correr V1 local  
- [`docs/trainOrder.md`](docs/trainOrder.md) — ordem sugerida treino/teste  
- [`docs/README.md`](docs/README.md) — produto e arquitetura  
- [`docs/developmentPlan.md`](docs/developmentPlan.md) — plano de fases  
- [`docs/modelOrionContract.md`](docs/modelOrionContract.md) — formato `model.orion`  
- [`neural-core/README.md`](neural-core/README.md) — CLI Python detalhado  

## Próximos passos sugeridos (produto)

- Manter **V1 local** estável e documentada.  
- Evoluir **decodificação** (sampling, penalizações) e **capacidade** do modelo de forma controlada.  
- Integrar `neural-runtime` com o Orion Engine quando fizer sentido.
