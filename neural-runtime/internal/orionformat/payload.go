package orionformat

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

var payloadMagic = []byte{'O', 'R', 'P', 'Y', '0', '1'}

const dtypeFloat32 = 1

type Tensor struct {
	Name  string
	Shape []int
	Data  []float32
}

func ParsePayloadPlaintext(data []byte) (configJSON, vocabJSON []byte, tensors map[string]*Tensor, err error) {
	if len(data) < len(payloadMagic)+4 {
		return nil, nil, nil, errors.New("truncated payload")
	}
	if !bytes.Equal(data[0:len(payloadMagic)], payloadMagic) {
		return nil, nil, nil, errors.New("invalid payload magic")
	}
	off := len(payloadMagic)
	if len(data) < off+4 {
		return nil, nil, nil, errors.New("truncated config length")
	}
	cfgLen := int(binary.LittleEndian.Uint32(data[off:]))
	off += 4
	if len(data) < off+cfgLen+4 {
		return nil, nil, nil, errors.New("truncated config body")
	}
	configJSON = append([]byte(nil), data[off:off+cfgLen]...)
	off += cfgLen
	vocLen := int(binary.LittleEndian.Uint32(data[off:]))
	off += 4
	if len(data) < off+vocLen+4 {
		return nil, nil, nil, errors.New("truncated vocab")
	}
	vocabJSON = append([]byte(nil), data[off:off+vocLen]...)
	off += vocLen
	nTensors := int(binary.LittleEndian.Uint32(data[off:]))
	off += 4
	tensors = make(map[string]*Tensor, nTensors)
	for i := 0; i < nTensors; i++ {
		if len(data) < off+2 {
			return nil, nil, nil, errors.New("truncated tensor key length")
		}
		kl := int(binary.LittleEndian.Uint16(data[off:]))
		off += 2
		if len(data) < off+kl+1+1 {
			return nil, nil, nil, errors.New("truncated tensor key")
		}
		name := string(data[off : off+kl])
		off += kl
		dt := data[off]
		off++
		if dt != dtypeFloat32 {
			return nil, nil, nil, fmt.Errorf("unsupported dtype %d", dt)
		}
		ndim := int(data[off])
		off++
		shape := make([]int, ndim)
		for j := 0; j < ndim; j++ {
			if len(data) < off+8 {
				return nil, nil, nil, errors.New("truncated shape")
			}
			shape[j] = int(binary.LittleEndian.Uint64(data[off:]))
			off += 8
		}
		if len(data) < off+8 {
			return nil, nil, nil, errors.New("truncated nbytes")
		}
		nbytes := int(binary.LittleEndian.Uint64(data[off:]))
		off += 8
		if nbytes%4 != 0 {
			return nil, nil, nil, errors.New("tensor bytes not multiple of 4")
		}
		nfloat := nbytes / 4
		if len(data) < off+nbytes {
			return nil, nil, nil, errors.New("truncated tensor data")
		}
		raw := data[off : off+nbytes]
		off += nbytes
		elems := nfloat
		want := 1
		for _, d := range shape {
			want *= d
		}
		if elems != want {
			return nil, nil, nil, fmt.Errorf("shape/data mismatch for %s", name)
		}
		buf := make([]float32, elems)
		for k := 0; k < elems; k++ {
			buf[k] = math.Float32frombits(binary.LittleEndian.Uint32(raw[k*4 : k*4+4]))
		}
		tensors[name] = &Tensor{Name: name, Shape: shape, Data: buf}
	}
	if off != len(data) {
		return nil, nil, nil, errors.New("trailing payload bytes")
	}
	return configJSON, vocabJSON, tensors, nil
}
