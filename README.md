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
| Runtime Go (API, loader) | Fase 7 — `neural-runtime/` com `go.mod` |

Detalhe das fases e entregáveis: **`docs/developmentPlan.md`**.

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
- **Produto e arquitetura:** `docs/README.md`
- **Dimensões e pipeline neural (V1):** `docs/docs.md`
- **Plano de desenvolvimento:** `docs/developmentPlan.md`
- **Contrato do ficheiro `model.orion`:** `docs/modelOrionContract.md`

## Próximos passos sugeridos

- Refinar **Fase 6** (compressão opcional, assinatura, alinhamento com loader Go).
- Evoluir **`neural-runtime`** para carregar o modelo e expor API HTTP alinhada ao Orion Engine.
- Atualizar **este README** sempre que uma fase fechar ou mudar o fluxo de execução.
