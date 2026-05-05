package model

import (
	"fmt"
	"math"

	"github.com/neocoode/orionneural/neural-runtime/internal/config"
	"github.com/neocoode/orionneural/neural-runtime/internal/orionformat"
	"github.com/neocoode/orionneural/neural-runtime/internal/tokenizer"
)

type Engine struct {
	cfg     *config.ModelConfig
	tok     *tokenizer.Tokenizer
	weight  map[string]*orionformat.Tensor
	modelID string
}

func NewEngine(bundle *orionformat.Bundle) (*Engine, error) {
	cfg, err := config.ParseModelConfigJSON(bundle.ConfigJSON)
	if err != nil {
		return nil, err
	}
	tok, err := tokenizer.NewFromJSON(bundle.VocabJSON, cfg)
	if err != nil {
		return nil, err
	}
	mid := ""
	if bundle.Header != nil {
		mid = bundle.Header.ModelID
	}
	return &Engine{cfg: cfg, tok: tok, weight: bundle.Tensors, modelID: mid}, nil
}

func (e *Engine) ModelID() string { return e.modelID }

func (e *Engine) w(name string) *orionformat.Tensor {
	t, ok := e.weight[name]
	if !ok {
		panic(fmt.Sprintf("missing weight %q", name))
	}
	return t
}

func (e *Engine) Complete(prompt string) string {
	st := e.cfg.Special
	maxNew := e.cfg.TrainingHyperparams.InferenceMaxNewTokens
	if maxNew <= 0 {
		maxNew = 64
	}
	maxPos := e.cfg.MaxPositions
	ids := append(append([]int{st.BosID}, e.tok.Encode(prompt)...), st.EosID)
	for step := 0; step < maxNew; step++ {
		window := ids
		if len(window) > maxPos {
			window = ids[len(ids)-maxPos:]
		}
		logits := e.forwardLastLogits(window)
		next := argmax(logits)
		ids = append(ids, next)
		if next == st.EosID {
			break
		}
	}
	return e.tok.Decode(ids, true)
}

func argmax(x []float32) int {
	bi := 0
	bv := x[0]
	for i := 1; i < len(x); i++ {
		if x[i] > bv {
			bv = x[i]
			bi = i
		}
	}
	return bi
}

func (e *Engine) forwardLastLogits(ids []int) []float32 {
	d := e.cfg.EmbeddingDim
	seq := len(ids)
	h := e.forwardToHidden(ids)
	last := h[(seq-1)*d : seq*d]
	vocab := e.cfg.ProjectionVocabDim
	return linearRow(last, d, e.w("lm_head.weight"), nil, vocab)
}

func (e *Engine) forwardToHidden(ids []int) []float32 {
	d := e.cfg.EmbeddingDim
	seq := len(ids)
	vocab := e.cfg.VocabSize
	maxPos := e.cfg.MaxPositions
	ffn := e.cfg.FFNHiddenDim

	tok := e.w("embedding.weight")
	pos := e.w("pos_embedding.weight")

	x := make([]float32, seq*d)
	for s := 0; s < seq; s++ {
		id := ids[s]
		if id < 0 || id >= vocab {
			id = e.cfg.Special.UnkID
		}
		copy(x[s*d:(s+1)*d], tok.Data[id*d:(id+1)*d])
		pi := s
		if pi >= maxPos {
			pi = maxPos - 1
		}
		for k := 0; k < d; k++ {
			x[s*d+k] += pos.Data[pi*d+k]
		}
	}

	ln1w := e.w("block.ln1.weight")
	ln1b := e.w("block.ln1.bias")
	xln := layerNorm(x, seq, d, ln1w, ln1b, 1e-5)

	inW := e.w("block.attn.in_proj_weight")
	inB := e.w("block.attn.in_proj_bias")
	qkv := linear2D(xln, seq, d, inW, inB, 3*d)

	Q := make([]float32, seq*d)
	K := make([]float32, seq*d)
	V := make([]float32, seq*d)
	for s := 0; s < seq; s++ {
		base := s * 3 * d
		copy(Q[s*d:(s+1)*d], qkv[base:base+d])
		copy(K[s*d:(s+1)*d], qkv[base+d:base+2*d])
		copy(V[s*d:(s+1)*d], qkv[base+2*d:base+3*d])
	}

	scores := make([]float32, seq*seq)
	scale := float32(1.0 / math.Sqrt(float64(d)))
	for i := 0; i < seq; i++ {
		for j := 0; j < seq; j++ {
			if j > i {
				scores[i*seq+j] = -1e9
				continue
			}
			var dot float32
			for k := 0; k < d; k++ {
				dot += Q[i*d+k] * K[j*d+k]
			}
			scores[i*seq+j] = dot * scale
		}
	}
	for i := 0; i < seq; i++ {
		softmaxInPlace(scores[i*seq : i*seq+seq])
	}

	ctx := make([]float32, seq*d)
	for i := 0; i < seq; i++ {
		for k := 0; k < d; k++ {
			var sum float32
			for j := 0; j < seq; j++ {
				sum += scores[i*seq+j] * V[j*d+k]
			}
			ctx[i*d+k] = sum
		}
	}

	outW := e.w("block.attn.out_proj.weight")
	outB := e.w("block.attn.out_proj.bias")
	attnOut := linear2D(ctx, seq, d, outW, outB, d)
	for i := range x {
		x[i] += attnOut[i]
	}

	ln2w := e.w("block.ln2.weight")
	ln2b := e.w("block.ln2.bias")
	xln2 := layerNorm(x, seq, d, ln2w, ln2b, 1e-5)

	ff0w := e.w("block.ff.0.weight")
	ff0b := e.w("block.ff.0.bias")
	h1 := linear2D(xln2, seq, d, ff0w, ff0b, ffn)
	for i := range h1 {
		if h1[i] < 0 {
			h1[i] = 0
		}
	}
	ff2w := e.w("block.ff.2.weight")
	ff2b := e.w("block.ff.2.bias")
	h2 := linear2D(h1, seq, ffn, ff2w, ff2b, d)
	for i := range x {
		x[i] += h2[i]
	}

	lnfw := e.w("ln_f.weight")
	lnfb := e.w("ln_f.bias")
	return layerNorm(x, seq, d, lnfw, lnfb, 1e-5)
}

func linear2D(x []float32, seq, in int, w *orionformat.Tensor, b *orionformat.Tensor, out int) []float32 {
	y := make([]float32, seq*out)
	for s := 0; s < seq; s++ {
		for o := 0; o < out; o++ {
			sum := float32(0)
			if b != nil {
				sum = b.Data[o]
			}
			for i := 0; i < in; i++ {
				sum += x[s*in+i] * w.Data[o*in+i]
			}
			y[s*out+o] = sum
		}
	}
	return y
}

func linearRow(x []float32, in int, w *orionformat.Tensor, b *orionformat.Tensor, out int) []float32 {
	y := make([]float32, out)
	for o := 0; o < out; o++ {
		sum := float32(0)
		if b != nil {
			sum = b.Data[o]
		}
		for i := 0; i < in; i++ {
			sum += x[i] * w.Data[o*in+i]
		}
		y[o] = sum
	}
	return y
}

func layerNorm(x []float32, seq, d int, gamma, beta *orionformat.Tensor, eps float64) []float32 {
	y := make([]float32, len(x))
	for s := 0; s < seq; s++ {
		base := s * d
		var mean float64
		for i := 0; i < d; i++ {
			mean += float64(x[base+i])
		}
		mean /= float64(d)
		var varv float64
		for i := 0; i < d; i++ {
			t := float64(x[base+i]) - mean
			varv += t * t
		}
		varv /= float64(d)
		invStd := 1.0 / math.Sqrt(varv+eps)
		for i := 0; i < d; i++ {
			nv := (float64(x[base+i]) - mean) * invStd
			y[base+i] = float32(nv)*gamma.Data[i] + beta.Data[i]
		}
	}
	return y
}

func softmaxInPlace(x []float32) {
	maxv := x[0]
	for i := 1; i < len(x); i++ {
		if x[i] > maxv {
			maxv = x[i]
		}
	}
	var sum float64
	for i := range x {
		x[i] = float32(math.Exp(float64(x[i] - maxv)))
		sum += float64(x[i])
	}
	inv := 1.0 / sum
	for i := range x {
		x[i] = float32(float64(x[i]) * inv)
	}
}
