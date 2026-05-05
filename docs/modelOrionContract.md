# Contrato do arquivo `model.orion` (Orion Neural)

Este documento fixa o **contrato lógico** do artefato binário `model.orion` para implementações em Python (`neural-core/orion_neural/serialization/`) e Go (`neural-runtime/internal/orionformat/`). Detalhes de layout byte-a-byte serão definidos na Fase 6; aqui permanecem **campos obrigatórios**, **semântica** e **evolução por versão**.

---

## Visão geral

| Camada | Conteúdo | Visibilidade |
|--------|------------|--------------|
| Header | Metadados de identificação e integridade | Público (não criptografado) |
| Payload | Config do modelo, vocabulário, tensores | Cifrado (AES-256) + opcional compressão |

Fluxo de carga no runtime: **ler arquivo → validar header e checksum do payload → decifrar payload → desserializar tensores** (alinhado a `docs/README.md` §10–12).

---

## Versão do formato (`format_version`)

O campo **`format_version`** no header (número inteiro positivo) identifica a **versão do contrato de arquivo**, não a versão do modelo nem do produto Orion.

| `format_version` | Estado | Resumo |
|------------------|--------|--------|
| **1** | Atual (V1) | Header público fixo conforme tabela abaixo; payload AES-256; checksum SHA-256 do ciphertext do payload (ou do payload claro antes de cifrar — implementação deve documentar qual lado é hasheado na v1). |
| *futuro* | Planejado | Novas linhas na tabela “Changelog” abaixo antes de alterar o leitor. |

**Regra:** qualquer mudança incompatível no layout do header ou na semântica do payload exige **incremento** de `format_version` e entrada no changelog.

---

## Header público (format_version = 1)

Campos lógicos obrigatórios (ordem física no binário será especificada na implementação):

| Campo | Tipo lógico | Descrição |
|-------|----------------|-----------|
| `magic` | ASCII 4 bytes | Constante literal `ORION` (0x4F52494F4E) |
| `format_version` | uint32 LE | Versão do contrato de arquivo; V1 = `1` |
| `model_id` | UTF-8 string com comprimento prefixado ou campo de tamanho fixo | Identificador único do modelo (ex.: UUID ou slug versionado) |
| `created_at` | UTC, ISO-8601 ou Unix epoch uint64 | Momento de exportação do artefato |
| `encryption` | enum / string curta | V1: `AES256` |
| `payload_checksum` | 32 bytes | SHA-256 sobre o blob que a implementação definir como “payload protegido” (documentar se é ciphertext ou plaintext) |
| `payload_byte_length` | uint64 | Tamanho em bytes do payload cifrado no arquivo |

Campos opcionais futuros (não fazem parte da V1 sem bump de `format_version`): assinatura assimétrica, `training_run_id`, `min_runtime_version`.

---

## Payload cifrado (plaintext interno após decifrar, V1)

Conteúdo lógico esperado dentro do payload em claro (ordem e serialização na Fase 6):

- Configuração do modelo (hiperparâmetros alinhados a `docs/docs.md` “Dimensões Base da V1” e evoluções).
- Vocabulário ou referência a vocabulário externo versionado.
- Matrizes: embeddings, posição, projeções attention (Wq/Wk/Wv), FFN, projeção ao vocabulário.

Nenhuma chave ou segredo deve ser embutido no arquivo.

---

## Criptografia e integridade (V1)

- **Algoritmo:** AES-256. Modo recomendado: **GCM** (confidencialidade + autenticação do ciphertext) ou combinação explicitada na implementação.
- **Chave:** derivada ou carregada **apenas** fora do repositório (variável de ambiente, secret manager, HSM). Ver `.env.example` na raiz para o nome sugerido da variável.
- **Checksum no header:** SHA-256 para detecção de corrupção ou mismatch antes da decifragem (complementar ao MAC do GCM se usado).

---

## Política de segredos (repositório)

- Não commitar: chaves AES, keystores, arquivos `*.orion` de produção com dados sensíveis se a política da empresa assim exigir, PEMs de assinatura, ou dumps de memória.
- Padrões adicionais no `.gitignore` cobrem chaves locais com sufixo sugerido e artefatos de modelo/checkpoint.
- Rotação de chave e gestão de `model_id` ficam fora deste contrato (operacional).

---

## Layout binário V1 (implementação Python)

**`payload_checksum` (V1):** SHA-256 dos bytes **cifrados** armazenados no ficheiro (blob `nonce ‖ ciphertext‖tag` da GCM), antes da decifragem.

### Header (ordem, little-endian)

| Campo | Tamanho | Notas |
|-------|---------|--------|
| `magic` | 8 | Constante `ORION` + três bytes `0x00` |
| `format_version` | 4 | `uint32`, valor `1` |
| `model_id_len` | 2 | `uint16` |
| `model_id` | variável | UTF-8 |
| `created_at_unix` | 8 | `uint64`, epoch UTC |
| `encryption` | 4 | `uint32`, `1` = AES-256-GCM (nonce 12 bytes + ciphertext com tag) |
| `payload_sha256` | 32 | SHA-256 do blob cifrado |
| `payload_byte_length` | 8 | `uint64`, tamanho do blob após o header |

O ficheiro completo é **`header ‖ blob_cifrado`**.

### Payload em claro (antes de AES-GCM)

Prefixo **`ORPY01`**, seguido de:

1. `uint32` tamanho + bytes da **config** (mesmo JSON que `modelConfigV1.json` / snapshot).
2. `uint32` tamanho + bytes do **vocabulário** (mesmo JSON que `vocabulary.json`).
3. `uint32` número de tensores; para cada tensor: `uint16` tamanho do nome, nome UTF-8, `uint8` dtype (`1` = float32), `uint8` número de dimensões, para cada dim `uint64`, `uint64` nbytes, bytes row-major C (`numpy` / `torch` float32).

Chave: variável de ambiente **`ORION_MODEL_AES_KEY`**, 32 bytes em **hexadecimal (64 caracteres)** ou **Base64** standard.

---

## Changelog do formato

| Data | format_version | Alteração |
|------|----------------|-----------|
| 2026-05-05 | 1 | Contrato lógico + layout binário V1: header público, payload AES-256-GCM, SHA-256 do ciphertext, `orion_neural.serialization`. |

---

## Referências

- `docs/README.md` — §10 Pipeline de inferência, §11 Estrutura do arquivo model, §12 Segurança.
- `docs/docs.md` — Seções “Arquivo do Modelo”, “Segurança do Modelo”, “Payload Criptografado”.
- `docs/developmentPlan.md` — Fase 0.5 e Fase 6.
