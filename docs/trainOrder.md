# Ordem certa para treinar e testar a LLM (V1 local)

Segue esta sequência na **raiz do repositório** (`orionNeural/`). Comandos assumem `npm` e venv já criado em `neural-core/pyvenv/` (passo 1). Para **`ORION_MODEL_AES_KEY`**, usa um ficheiro **`.env`** na raiz (modelo em **`.env.example`**); os scripts npm relevantes carregam-no automaticamente.

---

## 1. Uma vez (ou após clonar)

```bash
npm run install:all
```

Isto instala dependências Python (PyTorch, pacote `orion_neural`) e módulos Go.

---

## 2. Preparar os dados de treino (escolhe **um** caminho)

| Objetivo | O que fazer |
|----------|-------------|
| **A — Ficheiros novos (fluxo pendente)** | Copia os teus `.jsonl` para **`storage/datasets/pending/`** (formato: `input` / `output` por linha). Depois usa `npm run train:pending` ou `npm run train:auto` (se houver `.jsonl` em `pending/`, o `train:auto` usa essa pasta). |
| **B — Dataset já aprovado no repo** | Usa `npm run train` (toy) ou `npm run train:testMass` (massa maior em `approved/`). Para **tudo** o que está em `approved/` de uma vez: **`npm run train:all`**. Para **approved + pending** juntos e já deixar a **versão ativa**: **`npm run train:allAndVersion`**. |
| **C — Automático** | `npm run train:auto` — se existir **algum** `.jsonl` em **`pending/`**, treina com **`--from-pending`** e **promove** para **`approved/`** no fim; senão treina com **`toyDataset.jsonl`**. **Atenção:** sem ficheiros em `pending/`, cada `train:auto` cria uma run nova no **toy**; isso **não** substitui um modelo bom antigo na inferência, porque `prompt` e `infer:ola` escolhem a run com **menor valLoss final** em `metrics.json`, não a pasta `run_*` mais recente. Há massa de exemplo em **`pending/`** (`pendingTrainMass.jsonl`, `conversationMass.jsonl`, `subjectMass*.jsonl`). |

Com **`train:auto`** e ficheiros em `pending/`, o promote já está **incluído** (não precisas de `train:pending:promote` em separado). Para treinar a partir de `pending/` **sem** mover: `npm run train:pending`.

---

## 3. Treinar

Exemplos (na raiz):

```bash
npm run train:auto
npm run train:auto -- --epochs 10
npm run train:all
npm run train:all -- --epochs 50
npm run train:allAndVersion
npm run train:allAndVersion -- --epochs 80
npm run train:pending
npm run train
```

No fim, o terminal mostra `run_dir=.../storage/models/training/run_<stamp>/`.

Com **`npm run train:auto`**, após o treino corre o **`scripts/bumpModelArtifactVersion.py`**: cria **`storage/models/versions/vNNNN/`** com cópias do checkpoint e métricas e, se existir **`ORION_MODEL_AES_KEY`**, exporta **`model.orion`** para essa pasta. O contador fica em **`storage/models/versions/registry.json`**. Para o serviço Go usar essa build: **`npm run model:active -- vNNNN`**, ou de uma vez **`npm run train:autoAndVersion`** (treina + bump + copia para **`active/`**). Se não houver `.orion` mas houver **`checkpoint.pt`**, o **`model:active`** (e o passo final do **`train:autoAndVersion`**) exporta na hora **se** a chave estiver no **`.env`** ou no ambiente.

---

## 4. Testar a geração (Python)

`infer:ola` e `prompt` usam por defeito o **`checkpoint.pt` da versão ativa** (`storage/models/active/promptCheckpoint.txt`, preenchido por `model:active` / `train:autoAndVersion`). Se não existir ou for inválido, caem no **menor valLoss** (`scripts/selectBestTrainingRun.py`). Para só valLoss: `ORION_PROMPT_USE_BEST_VALLOSS=1`.

```bash
npm run infer:ola
```

Com prompt livre:

```bash
npm run prompt -- "Bom dia"
```

O `--` é necessário no npm para o texto ir para o script. Para forçar um checkpoint concreto:

```bash
ORION_CHECKPOINT=/caminho/absoluto/checkpoint.pt npm run prompt -- "Bom dia"
```

Ou, sem variável:

```bash
npm run infer -- --checkpoint neural-core/../storage/models/training/run_<stamp>/checkpoint.pt --prompt "Sua pergunta" --device cpu
```

(caminho relativo ao shell em `neural-core/` se fores manual: `--checkpoint ../storage/models/training/run_.../checkpoint.pt`.)

---

## 5. (Opcional) Binário `model.orion` + runtime Go

1. Define a chave: `export ORION_MODEL_AES_KEY=$(python3 -c "import secrets; print(secrets.token_hex(32))")`  
2. Exporta: `npm run export:orion -- --checkpoint storage/models/training/run_<stamp>/checkpoint.pt --output storage/models/active/model.orion`  
3. Sobe API: `npm run start` (mesma chave no ambiente).

Detalhe: **`docs/runV1.md`**.

---

## Resumo em uma linha

**Instalar → colocar dados (`pending/` ou usar `approved/`) → `npm run train:auto` (ou `train:pending` / `train`) → `npm run infer:ola` → (opcional) export + `npm run start`.**
