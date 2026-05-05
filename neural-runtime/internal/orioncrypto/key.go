package orioncrypto

import (
	"encoding/base64"
	"encoding/hex"
	"fmt"
	"os"
	"strings"
)

const envKey = "ORION_MODEL_AES_KEY"
const keyLen = 32

func LoadAESKeyFromEnv() ([]byte, error) {
	raw := strings.TrimSpace(os.Getenv(envKey))
	if raw == "" {
		return nil, fmt.Errorf("missing environment variable %s", envKey)
	}
	if len(raw) == 64 {
		out, err := hex.DecodeString(raw)
		if err == nil && len(out) == keyLen {
			return out, nil
		}
	}
	decoded, err := base64.StdEncoding.DecodeString(raw)
	if err != nil {
		return nil, fmt.Errorf("key must be 64-char hex or base64 of 32 bytes: %w", err)
	}
	if len(decoded) != keyLen {
		return nil, fmt.Errorf("base64 key must decode to exactly 32 bytes")
	}
	return decoded, nil
}
