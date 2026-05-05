# Orion Neural

## Resumo do projeto

**Orion Neural** é a LLM proprietária do ecossistema **Orion**: um modelo neural **incremental**, pensado para **execução local ou on‑premise**, com artefatos versionados (datasets, vocabulário, checkpoints) e evolução por fases até integração com o **Orion Engine** (resposta híbrida: regras / memória → modelo próprio → fallbacks externos, quando existirem).

Neste repositório vive o **núcleo em Python (PyTorch)** — tokenizer, mini Transformer (V1), treino e inferência —, a base do **runtime em Go** (`neural-runtime`), pastas de **`storage/`** e a documentação em **`docs/`**.

## Intenção

- **Produto:** reduzir dependência de APIs externas, manter **controlo sobre dados e modelo**, e permitir **aprendizado supervisionado e incremental** ao longo do tempo.
- **Código aberto neste âmbito:** disponibilizar o projeto de forma **pública** para **estudo**, **aprendizagem** e **uso pessoal / não comercial**, alinhado com a licença (ver abaixo). **Uso comercial** não está autorizado pelos termos atuais — quem quiser utilização empresarial deve contactar a titular.
- **Este README** deve ir sendo **atualizado** à medida que fases e integrações forem fechando.

## Autoria e contacto

| | |
|--|--|
| **Titular do código** | **Neocoode** |
| **Autor** | **Elio Gonçalves de Lima** |
| **E-mail** | [elio.designer@hotmail.com](mailto:elio.designer@hotmail.com) |

## Licença

O repositório está sob a **[PolyForm Noncommercial License 1.0.0](LICENSE)** (texto integral e avisos legais no ficheiro **[`LICENSE`](LICENSE)**).

**Em resumo (não substitui o texto legal):** é permitido **estudo**, **aprendizagem**, **uso pessoal** e outros fins **não comerciais** previstos na licença (incluindo certos usos institucionais descritos no documento). **Uso comercial** não é permitido ao abrigo destes termos.

## Estado atual (visão rápida)

| Área | Situação |
|------|-----------|
| Fundação repo, Git, contrato `model.orion` (especificação) | Fase 0 — ver `docs/modelOrionContract.md` |
| Dataset JSONL, config V1, loader | Fase 1 — `orion_neural.validation`, `storage/configs/` |
| Tokenizer + vocabulário | Fase 2 — `orion_neural.tokenizer`, `storage/vocab/vocabulary.json` |
| Mini Transformer (V1) | Fase 3 — `orion_neural.transformer` |
| Treino + checkpoints + métricas | Fase 4 — `orion_neural.training`, `storage/models/training/run_*` |
| Inferência greedy | Fase 5 — `orion_neural.inference` |
| Serialização binária + AES (`model.orion`) | Fase 6 — `orion_neural.serialization`, ver `docs/modelOrionContract.md` |
| Runtime Go (API, loader `.orion`) | Fase 7 — `neural-runtime/` (`cmd/orionruntime`, ver `neural-runtime/README.md`) |

Detalhe das fases e entregáveis: **`docs/developmentPlan.md`**.

## Foco atual: LLM V1 local

O trabalho prioritário é **rodar a V1 completa** no teu ambiente: **treinar** → **checkpoint** → **binário `model.orion`** → **runtime Go** que lê o binário e responde na API. Roteiro único passo a passo: **`docs/runV1.md`**. Estado do código por fase: **`docs/implementationStatus.md`**.

## Como correr o núcleo Python

Instruções completas (venv, treino, geração): **`neural-core/README.md`**.

Resumo:

```bash
cd neural-core
source pyvenv/bin/activate
pip install -r requirements.txt
python -m orion_neural.training.runTraining --dataset toyDataset.jsonl
python -m orion_neural.inference.runGenerate --checkpoint ../storage/models/training/run_<timestamp>/checkpoint.pt --prompt "Olá"
```

**Runtime Go** (ficheiro cifrado `model.orion`): ver **`neural-runtime/README.md`** (`ORION_MODEL_AES_KEY`, `./orionruntime -model ../storage/models/active/model.orion`).

## Scripts npm (raiz)

Com **Node.js** instalado, na raiz do repositório podes usar o [`package.json`](package.json) como atalho (não há dependências npm; só orquestração):

| Comando | Efeito |
|--------|--------|
| `npm run install:python` | Cria `neural-core/pyvenv` se faltar e instala `requirements.txt`. |
| `npm run install:go` | `go mod download` em `neural-runtime/`. |
| `npm run install:all` | `install:python` + `install:go`. |
| `npm run train` | Treino com dataset padrão `toyDataset.jsonl` (passa mais flags com `npm run train -- --epochs 5`). |
| `npm run infer -- --checkpoint ../storage/models/training/run_.../checkpoint.pt --prompt "Olá"` | Geração a partir de um checkpoint. |
| `npm run export:orion -- --checkpoint ... --output ...` | Exporta `model.orion` (define `ORION_MODEL_AES_KEY` no ambiente). |
| `npm run load:orion -- --orion ../storage/models/active/model.orion` | Carrega/valida um `.orion` (opcional `--verify-checkpoint`). |
| `npm run start` | Sobe o runtime Go (`go run`, modelo em `storage/models/active/model.orion`; exige `ORION_MODEL_AES_KEY`). |
| `npm run build:runtime` | Compila o binário `neural-runtime/orionruntime`. |
| `npm run reset:training` | Remove pastas `storage/models/training/run_*`. |
| `npm run reset:venv` | Apaga `neural-core/pyvenv`. |

Detalhe de cada ferramenta: **`neural-core/README.md`** e **`neural-runtime/README.md`**.

## Estrutura principal do repositório

```text
orionNeural/
├── neural-core/          # Python: pacote orion_neural (README com comandos)
├── neural-runtime/       # Go: módulo em go.mod
├── storage/              # configs, datasets, vocab, modelos
├── docs/                 # README de produto, plano, contratos, estado de implementação
├── docker/
├── LICENSE
└── README.md             # este ficheiro (evolutivo)
```

## Documentação

- **O que já foi implementado (registo):** [`docs/implementationStatus.md`](docs/implementationStatus.md)
- **Correr a V1 local (treino + binário + Go):** [`docs/runV1.md`](docs/runV1.md)
- **Produto e arquitetura:** `docs/README.md`
- **Dimensões e pipeline neural (V1):** `docs/docs.md`
- **Plano de desenvolvimento:** `docs/developmentPlan.md`
- **Contrato do ficheiro `model.orion`:** `docs/modelOrionContract.md`

## Próximos passos sugeridos

- Manter o fluxo **V1 local** documentado em **`docs/runV1.md`** (treino, binário, Go).
- **Docker** local e **Fases 8–10** (promotion, fallback, métricas) quando fizer sentido após a V1 estável no dia-a-dia.
- Refinar **Fase 6** (compressão opcional, assinatura) se precisares de evolução do formato.
- Integrar **`neural-runtime`** com o **Orion Engine** (fora deste repo).
