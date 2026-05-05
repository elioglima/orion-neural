# Orion Neural — runtime Go (`neural-runtime`)

Serviço HTTP que **carrega `model.orion`**, valida o header (magic `ORION`, checksum SHA-256 do ciphertext), **decifra AES-256-GCM** com a mesma semântica do Python (`orion_neural.serialization`) e executa **inferência greedy** com uma réplica em Go do `MiniTransformerLM` (pesos em `[]float32`, sem CGO).

## Requisitos

- Go **1.22+** (o `go.mod` fixa a toolchain do projeto).
- Ficheiro **`model.orion`** gerado pelo export Python.
- Variável **`ORION_MODEL_AES_KEY`** — 32 bytes em **hex 64 caracteres** ou **Base64** (igual ao núcleo Python).

Opcional: **`ORION_MODEL_PATH`** ou flag **`-model`** (predefinição relativa ao diretório de trabalho: `storage/models/active/model.orion`).

## Compilar e executar

Na raiz do repositório (para os caminhos `storage/` resolverem corretamente):

```bash
cd neural-runtime
go build -o orionruntime ./cmd/orionruntime
export ORION_MODEL_AES_KEY="<mesma chave usada no export>"
./orionruntime -addr :8080 -model ../storage/models/active/model.orion
```

Ou com `go run`:

```bash
cd neural-runtime
export ORION_MODEL_AES_KEY="..."
go run ./cmd/orionruntime -addr :8080 -model ../storage/models/active/model.orion
```

## API

| Método | Caminho | Descrição |
|--------|---------|-----------|
| `GET` | `/health` | `{"status":"ok","modelId":"..."}` |
| `POST` | `/v1/complete` | Corpo JSON `{"prompt":"..."}` → `{"text":"..."}` |

Exemplo:

```bash
curl -s http://127.0.0.1:8080/health
curl -s -X POST http://127.0.0.1:8080/v1/complete \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Olá"}'
```

## Pacotes internos

| Pacote | Função |
|--------|--------|
| `internal/orioncrypto` | Leitura da chave AES a partir do ambiente |
| `internal/orionformat` | Header V1, SHA-256, decrypt GCM, parse do payload `ORPY01` |
| `internal/config` | JSON `modelConfigV1` (campos necessários à inferência) |
| `internal/tokenizer` | Tokenização alinhada ao Python (regex Unicode) + decode |
| `internal/model` | Forward do mini Transformer + geração greedy |
| `internal/api` | Router **Gin** e timeouts via `http.Server` no `main` |

## Documentação

- Formato do ficheiro: `../docs/modelOrionContract.md`
- Plano de fases: `../docs/developmentPlan.md`
- O que está implementado: `../docs/implementationStatus.md`
