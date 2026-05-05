package api

import (
	"net/http"

	"github.com/gin-gonic/gin"

	"github.com/neocoode/orionneural/neural-runtime/internal/model"
)

type Server struct {
	eng *model.Engine
}

func NewServer(eng *model.Engine) *Server {
	return &Server{eng: eng}
}

func (s *Server) Handler() http.Handler {
	gin.SetMode(gin.ReleaseMode)
	r := gin.New()
	r.Use(gin.Recovery())

	r.GET("/health", func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{
			"status":  "ok",
			"modelId": s.eng.ModelID(),
		})
	})

	r.POST("/v1/complete", func(c *gin.Context) {
		var req struct {
			Prompt string `json:"prompt"`
		}
		if err := c.ShouldBindJSON(&req); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": "invalid json body"})
			return
		}
		text := s.eng.Complete(req.Prompt)
		c.JSON(http.StatusOK, gin.H{"text": text})
	})

	return r
}
