package tokenizer

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"

	"github.com/neocoode/orionneural/neural-runtime/internal/config"
)

var splitRE = regexp.MustCompile(`[\p{L}\p{N}\p{M}_]+|[^\p{L}\p{N}\p{M}\s]`)

type Tokenizer struct {
	cfg       *config.ModelConfig
	tokenToID map[string]int
	idToToken []string
}

func NewFromJSON(vocabJSON []byte, cfg *config.ModelConfig) (*Tokenizer, error) {
	var raw struct {
		TokenToID map[string]int `json:"tokenToId"`
		IDToToken []string       `json:"idToToken"`
	}
	if err := json.Unmarshal(vocabJSON, &raw); err != nil {
		return nil, err
	}
	if len(raw.IDToToken) != cfg.VocabSize {
		return nil, fmt.Errorf("idToToken length %d != vocabSize %d", len(raw.IDToToken), cfg.VocabSize)
	}
	return &Tokenizer{cfg: cfg, tokenToID: raw.TokenToID, idToToken: raw.IDToToken}, nil
}

func (t *Tokenizer) Encode(text string) []int {
	st := t.cfg.Special
	out := make([]int, 0, 16)
	for _, tok := range splitRE.FindAllString(strings.TrimSpace(text), -1) {
		id, ok := t.tokenToID[tok]
		if !ok {
			id = st.UnkID
		}
		out = append(out, id)
	}
	return out
}

func (t *Tokenizer) Decode(ids []int, skipSpecial bool) string {
	st := t.cfg.Special
	skip := map[int]struct{}{
		st.PadID: {},
		st.UnkID: {},
		st.BosID: {},
		st.EosID: {},
	}
	var parts []string
	for _, id := range ids {
		if id < 0 || id >= len(t.idToToken) {
			continue
		}
		if skipSpecial {
			if _, y := skip[id]; y {
				continue
			}
		}
		tok := t.idToToken[id]
		if strings.HasPrefix(tok, "__unused_") {
			continue
		}
		parts = append(parts, tok)
	}
	return strings.TrimSpace(strings.Join(parts, " "))
}
