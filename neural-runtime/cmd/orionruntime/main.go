package main

import (
	"flag"
	"log"
	"net/http"
	"os"
	"time"

	"github.com/neocoode/orionneural/neural-runtime/internal/api"
	"github.com/neocoode/orionneural/neural-runtime/internal/model"
	"github.com/neocoode/orionneural/neural-runtime/internal/orioncrypto"
	"github.com/neocoode/orionneural/neural-runtime/internal/orionformat"
)

func main() {
	addr := flag.String("addr", ":8080", "HTTP listen address")
	modelPath := flag.String("model", "", "path to model.orion (default ORION_MODEL_PATH or storage/models/active/model.orion)")
	flag.Parse()

	mp := *modelPath
	if mp == "" {
		mp = os.Getenv("ORION_MODEL_PATH")
	}
	if mp == "" {
		mp = "storage/models/active/model.orion"
	}

	key, err := orioncrypto.LoadAESKeyFromEnv()
	if err != nil {
		log.Fatal(err)
	}

	bundle, err := orionformat.LoadBundle(mp, key)
	if err != nil {
		log.Fatalf("load model: %v", err)
	}

	eng, err := model.NewEngine(bundle)
	if err != nil {
		log.Fatalf("engine: %v", err)
	}

	srv := &http.Server{
		Addr:              *addr,
		Handler:           api.NewServer(eng).Handler(),
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       60 * time.Second,
		WriteTimeout:      120 * time.Second,
	}

	log.Printf("orion-runtime listening on %s model=%s modelId=%s", *addr, mp, eng.ModelID())
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatal(err)
	}
}
