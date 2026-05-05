package orionformat

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
)

var headerMagic = []byte{'O', 'R', 'I', 'O', 'N', 0, 0, 0}

const (
	FormatVersionV1       = 1
	EncryptionAES256GCMV1 = 1
)

type HeaderV1 struct {
	FormatVersion      uint32
	ModelID            string
	CreatedAtUnix      uint64
	Encryption         uint32
	PayloadSHA256      []byte
	PayloadByteLength  uint64
}

func ParseHeaderV1(data []byte) (*HeaderV1, int, error) {
	if len(data) < 8+4+2 {
		return nil, 0, errors.New("truncated header")
	}
	if !bytes.Equal(data[0:8], headerMagic) {
		return nil, 0, errors.New("invalid magic")
	}
	off := 8
	ver := binary.LittleEndian.Uint32(data[off:])
	off += 4
	idLen := int(binary.LittleEndian.Uint16(data[off:]))
	off += 2
	if idLen < 0 || off+idLen > len(data) {
		return nil, 0, errors.New("invalid model_id length")
	}
	tail := 8 + 4 + 32 + 8
	if off+idLen+tail > len(data) {
		return nil, 0, errors.New("truncated header")
	}
	modelID := string(data[off : off+idLen])
	off += idLen
	created := binary.LittleEndian.Uint64(data[off:])
	off += 8
	enc := binary.LittleEndian.Uint32(data[off:])
	off += 4
	hash := make([]byte, 32)
	copy(hash, data[off:off+32])
	off += 32
	plen := binary.LittleEndian.Uint64(data[off:])
	off += 8
	h := &HeaderV1{
		FormatVersion:     ver,
		ModelID:           modelID,
		CreatedAtUnix:     created,
		Encryption:        enc,
		PayloadSHA256:     hash,
		PayloadByteLength: plen,
	}
	if h.FormatVersion != FormatVersionV1 {
		return nil, 0, fmt.Errorf("unsupported format_version %d", h.FormatVersion)
	}
	if h.Encryption != EncryptionAES256GCMV1 {
		return nil, 0, fmt.Errorf("unsupported encryption %d", h.Encryption)
	}
	return h, off, nil
}
