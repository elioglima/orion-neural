package config

import (
	"encoding/json"
)

type ModelConfig struct {
	EmbeddingDim         int            `json:"embeddingDim"`
	VocabSize            int            `json:"vocabSize"`
	MaxPositions         int            `json:"maxPositions"`
	FFNHiddenDim         int            `json:"ffnHiddenDim"`
	ProjectionVocabDim   int            `json:"projectionVocabDim"`
	Special              SpecialTokens  `json:"specialTokens"`
	TrainingHyperparams  TrainingHyper  `json:"trainingHyperparams"`
}

type SpecialTokens struct {
	PadID int `json:"padId"`
	UnkID int `json:"unkId"`
	BosID int `json:"bosId"`
	EosID int `json:"eosId"`
}

type TrainingHyper struct {
	InferenceMaxNewTokens int `json:"inferenceMaxNewTokens"`
}

func ParseModelConfigJSON(data []byte) (*ModelConfig, error) {
	var c ModelConfig
	if err := json.Unmarshal(data, &c); err != nil {
		return nil, err
	}
	return &c, nil
}
