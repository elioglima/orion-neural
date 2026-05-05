package orionformat

import (
	"crypto/aes"
	"crypto/cipher"
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
)

const nonceLen = 12

type Bundle struct {
	Header    *HeaderV1
	ConfigJSON []byte
	VocabJSON  []byte
	Tensors    map[string]*Tensor
}

func LoadBundle(path string, key []byte) (*Bundle, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	h, headerLen, err := ParseHeaderV1(raw)
	if err != nil {
		return nil, err
	}
	if len(raw) < headerLen+int(h.PayloadByteLength) {
		return nil, errors.New("file shorter than header claims")
	}
	blob := raw[headerLen : headerLen+int(h.PayloadByteLength)]
	sum := sha256.Sum256(blob)
	if len(h.PayloadSHA256) != 32 {
		return nil, errors.New("invalid header hash length")
	}
	for i := range 32 {
		if sum[i] != h.PayloadSHA256[i] {
			return nil, errors.New("payload checksum mismatch")
		}
	}
	if len(blob) < nonceLen+16 {
		return nil, errors.New("encrypted blob too short")
	}
	nonce := blob[:nonceLen]
	ct := blob[nonceLen:]
	block, err := aes.NewCipher(key)
	if err != nil {
		return nil, err
	}
	gcm, err := cipher.NewGCM(block)
	if err != nil {
		return nil, err
	}
	plain, err := gcm.Open(nil, nonce, ct, nil)
	if err != nil {
		return nil, fmt.Errorf("decrypt: %w", err)
	}
	cfg, voc, tens, err := ParsePayloadPlaintext(plain)
	if err != nil {
		return nil, err
	}
	return &Bundle{Header: h, ConfigJSON: cfg, VocabJSON: voc, Tensors: tens}, nil
}
