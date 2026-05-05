# Orion Neural — núcleo Python (`neural-core`)

Pacote **`orion_neural`**: carregamento de dataset, tokenizer, modelo Transformer mini (V1), treino em CPU e inferência greedy. A configuração ativa do modelo e do treino está em **`../storage/configs/modelConfigV1.json`** (relativo à raiz do repositório).

## Estrutura (`neural-core/` vs `orion_neural/`)

- **`neural-core/`** — pasta do **projeto Python** na raiz do monorepo: `pyproject.toml`, `requirements.txt`, venv recomendado (`pyvenv/`), e o código instalável.
- **`neural-core/orion_neural/`** — o **pacote importável** (`import orion_neural`, `python -m orion_neural.training.runTraining`). O nome da pasta tem de coincidir com o módulo Python; o `pyproject.toml` declara `include = ["orion_neural*"]`.

Ou seja: **não é duplicação errada** — `neural-core` é o *workspace* do núcleo; `orion_neural` é a biblioteca. No repositório, **`neural-runtime/`** é o módulo **Go** (com `cmd/` e `internal/`), separado do Python.

## Pré-requisitos

- Python **3.13+** recomendado (ambiente local testado com 3.13).
- Repositório clonado com a pasta **`storage/`** intacta (configs, datasets de exemplo).

## Ambiente virtual

O venv do projeto fica neste diretório:

```bash
cd neural-core
python3 -m venv pyvenv
source pyvenv/bin/activate
pip install -U pip setuptools wheel
pip install -r requirements.txt
```

O ficheiro `requirements.txt` instala dependências (`torch`, `numpy`) e o pacote em modo editável (`-e .`).

## Executar o treino

A partir de **`neural-core`**, com o venv ativo:

```bash
python -m orion_neural.training.runTraining --dataset toyDataset.jsonl
```

### Fluxo com ficheiros **pendentes** (`../storage/datasets/pending/`)

1. Copia ou gera um ou mais `.jsonl` na **raiz** de **`storage/datasets/pending/`** (sem subpastas; ver `pending/README.md`).
2. Treina fundindo **todos** os `.jsonl` dessa pasta:

```bash
python -m orion_neural.training.runTraining --from-pending
```

3. Opcional — após treino concluído, mover esses `.jsonl` para **`approved/`**:

```bash
python -m orion_neural.training.runTraining --from-pending --promote-pending
```

Na raiz do monorepo: `npm run train:pending` e `npm run train:pending:promote`.

Ordem geral sugerida (instalar → dados → treinar → testar): **`docs/trainOrder.md`**. Atalho **`npm run train:auto`** na raiz: com `.jsonl` em **`storage/datasets/pending/`** treina e **promove** para **`approved/`**; sem pendentes usa `toyDataset.jsonl`. Exemplo versionado: **`../storage/datasets/pending/pendingTrainMass.jsonl`**. Extras: `npm run train:auto -- --epochs 10`.

Opções úteis:

| Opção | Descrição |
|--------|-----------|
| `--dataset` | Nome do ficheiro JSONL dentro de `storage/datasets/approved/` (padrão: `toyDataset.jsonl`; para massa maior de teste: `testTrainingMass.jsonl`). Ignorado se usar `--from-pending`. |
| `--from-pending` | Usa todos os `*.jsonl` em `storage/datasets/pending/` como base de treino (ordem: nome do ficheiro). |
| `--promote-pending` | Só com `--from-pending`: após treino bem-sucedido, move cada `.jsonl` de `pending/` para `approved/`. |
| `--device` | `cpu` ou `cuda` (padrão: `cpu`). |
| `--epochs` | Sobrescreve só o número de épocas definido em `modelConfigV1.json` → `trainingHyperparams.epochs`. |

Saídas por run:

- `storage/models/training/run_<timestamp>/checkpoint.pt` — pesos do modelo.
- `storage/models/training/run_<timestamp>/metrics.json` — perdas por época.
- `storage/models/training/run_<timestamp>/modelConfigV1.snapshot.json` — cópia da config usada na run.
- `storage/vocab/vocabulary.json` — vocabulário gerado a partir do split de treino (atualizado a cada treino).

## Executar inferência (geração)

Indique o checkpoint de uma run concreta:

```bash
python -m orion_neural.inference.runGenerate \
  --checkpoint ../storage/models/training/run_<timestamp>/checkpoint.pt \
  --prompt "Qual é o seu nome?"
```

| Opção | Descrição |
|--------|-----------|
| `--checkpoint` | Caminho para `checkpoint.pt`. |
| `--prompt` | Texto de entrada (será tokenizado como no treino). |
| `--device` | `cpu` ou `cuda`. |

A config e o vocabulário lidos são os da raiz do repo (`storage/configs/modelConfigV1.json` e `storage/vocab/vocabulary.json`). Garanta que o vocabulário corresponde ao treino que produziu o checkpoint (ou volte a treinar para alinhar).

## Exportar e carregar `model.orion` (Fase 6)

Define **`ORION_MODEL_AES_KEY`**: 32 bytes em **hexadecimal (64 caracteres)** ou **Base64** (44 caracteres típicos). Exemplo de hex: `export ORION_MODEL_AES_KEY=$(python -c "import secrets; print(secrets.token_hex(32))")`.

**Exportar** a partir de um `checkpoint.pt` (usa `modelConfigV1.snapshot.json` na mesma pasta do checkpoint, se existir; caso contrário a config global do repo; vocabulário via paths da config):

```bash
python -m orion_neural.serialization.runExportOrion \
  --checkpoint ../storage/models/training/run_<timestamp>/checkpoint.pt \
  --output ../storage/models/active/model.orion
```

**Verificar** que o `.orion` contém os mesmos pesos que o checkpoint:

```bash
python -m orion_neural.serialization.runLoadOrion \
  --orion ../storage/models/active/model.orion \
  --verify-checkpoint ../storage/models/training/run_<timestamp>/checkpoint.pt
```

**Inferência** a partir do artefato cifrado (sem `checkpoint.pt`):

```bash
python -m orion_neural.serialization.runLoadOrion \
  --orion ../storage/models/active/model.orion \
  --prompt "Qual é o seu nome?" \
  --device cpu
```

Detalhe do formato: **`../docs/modelOrionContract.md`**.

**Consumo em Go:** após exportar `model.orion`, o serviço em **`../neural-runtime/`** carrega o mesmo formato (ver **`../neural-runtime/README.md`**).

## Resolução da raiz do repositório

Os scripts procuram **`storage/configs/modelConfigV1.json`** a partir do diretório de trabalho atual e pastas superiores. Execute normalmente a partir de **`neural-core`** ou da **raiz do repo**; não é necessário exportar `PYTHONPATH` manualmente após `pip install -e .`.

## Documentação relacionada

- O que já foi implementado: `../docs/implementationStatus.md`
- Licença (uso não comercial): `../LICENSE`
- Plano de fases: `../docs/developmentPlan.md`
- Contrato `model.orion`: `../docs/modelOrionContract.md`
- Visão de produto e arquitetura: `../docs/README.md`
