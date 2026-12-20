package server

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"log"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/Autumn-27/artex/agent"
)

// errGrokDeviceBusy is returned when too many device sign-ins are already waiting.
var errGrokDeviceBusy = errors.New("too many Grok sign-ins are waiting; finish or wait for one to expire")

const (
	maxGrokDeviceSessions = 32
	maxGrokDeviceTTL      = 15 * time.Minute
)

// grokDeviceSession is one in-memory device grant. deviceCode and bundle never
// go to the browser. The session is discarded after it is saved or expires.
type grokDeviceSession struct {
	deviceCode string
	interval   time.Duration
	expires    time.Time
	nextPoll   time.Time
	status     string
	bundle     string
	email      string
	client     *agent.GrokOAuthClient
	created    time.Time
}

type grokDeviceHub struct {
	mu   sync.Mutex
	byID map[string]*grokDeviceSession
}

func (s *Server) grokDeviceHub() *grokDeviceHub {
	s.grokMu.Lock()
	defer s.grokMu.Unlock()
	if s.grokDevices == nil {
		s.grokDevices = &grokDeviceHub{byID: map[string]*grokDeviceSession{}}
	}
	return s.grokDevices
}

func (h *grokDeviceHub) prune(now time.Time) {
	for id, sess := range h.byID {
		if sess == nil || !now.Before(sess.expires) {
			delete(h.byID, id)
		}
	}
}

func (h *grokDeviceHub) start(ctx context.Context, client *agent.GrokOAuthClient) (map[string]any, error) {
	h.mu.Lock()
	h.prune(time.Now())
	if len(h.byID) >= maxGrokDeviceSessions {
		h.mu.Unlock()
		return nil, errGrokDeviceBusy
	}
	h.mu.Unlock()
	code, err := client.StartDevice(ctx)
	if err != nil {
		return nil, err
	}
	var raw [32]byte
	if _, err := rand.Read(raw[:]); err != nil {
		return nil, errors.New("grok oauth: could not start sign-in")
	}
	id := hex.EncodeToString(raw[:])
	now := time.Now()
	expires := now.Add(code.ExpiresIn)
	if code.ExpiresIn <= 0 || code.ExpiresIn > maxGrokDeviceTTL {
		expires = now.Add(maxGrokDeviceTTL)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	h.prune(now)
	if len(h.byID) >= maxGrokDeviceSessions {
		return nil, errGrokDeviceBusy
	}
	h.byID[id] = &grokDeviceSession{
		deviceCode: code.DeviceCode,
		interval:   code.Interval,
		expires:    expires,
		nextPoll:   now.Add(code.Interval),
		status:     "pending",
		client:     client,
		created:    now,
	}
	out := map[string]any{
		"session_id":       id,
		"user_code":        code.UserCode,
		"verification_uri": code.VerificationURI,
		"interval":         int(code.Interval.Seconds()),
		"expires_in":       int(time.Until(expires).Seconds()),
	}
	if code.VerificationURIComplete != "" {
		out["verification_uri_complete"] = code.VerificationURIComplete
	}
	return out, nil
}

func (h *grokDeviceHub) poll(ctx context.Context, id string) (string, string, time.Duration, error) {
	h.mu.Lock()
	sess := h.byID[id]
	if sess == nil || !time.Now().Before(sess.expires) {
		delete(h.byID, id)
		h.mu.Unlock()
		return "expired", "", 0, nil
	}
	if sess.status == "complete" {
		email := sess.email
		h.mu.Unlock()
		return "complete", email, 0, nil
	}
	if time.Now().Before(sess.nextPoll) {
		wait := sess.interval
		h.mu.Unlock()
		return "pending", "", wait, nil
	}
	deviceCode := sess.deviceCode
	client := sess.client
	interval := sess.interval
	h.mu.Unlock()
	if client == nil || deviceCode == "" {
		return "expired", "", 0, nil
	}

	result, err := client.Poll(ctx, deviceCode)
	if err != nil {
		return "", "", 0, err
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	sess = h.byID[id]
	if sess == nil || !time.Now().Before(sess.expires) {
		delete(h.byID, id)
		return "expired", "", 0, nil
	}
	switch result.Status {
	case "pending":
		sess.nextPoll = time.Now().Add(interval)
		return "pending", "", interval, nil
	case "slow_down":
		interval += 5 * time.Second
		if interval > time.Minute {
			interval = time.Minute
		}
		sess.interval = interval
		sess.nextPoll = time.Now().Add(interval)
		return "slow_down", "", interval, nil
	case "complete":
		raw, err := result.Bundle.Marshal()
		if err != nil {
			return "", "", 0, errors.New("grok oauth: could not finish sign-in")
		}
		sess.bundle = raw
		sess.email = result.Bundle.Hint()
		sess.status = "complete"
		sess.deviceCode = ""
		return "complete", sess.email, 0, nil
	case "expired", "denied":
		delete(h.byID, id)
		return result.Status, "", 0, nil
	default:
		return "", "", 0, errors.New("grok oauth: could not finish sign-in")
	}
}

// completedBundle copies a finished sign-in. The session stays until discard,
// so a failed save can be retried.
func (h *grokDeviceHub) completedBundle(id string) (string, string, error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	sess := h.byID[id]
	if sess == nil || !time.Now().Before(sess.expires) {
		delete(h.byID, id)
		return "", "", errors.New("sign-in session expired or already used")
	}
	if sess.status != "complete" || sess.bundle == "" {
		return "", "", errors.New("sign in with Grok before saving")
	}
	return sess.bundle, sess.email, nil
}

func (h *grokDeviceHub) discard(id string) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if sess := h.byID[id]; sess != nil {
		sess.deviceCode = ""
		sess.bundle = ""
	}
	delete(h.byID, id)
}

// grokAccessFor returns the shared token source for a profile. The same pointer
// is handed to every config built from that row, so applyLLM's == still holds.
func (s *Server) grokAccessFor(id int64, raw, proxy string) agent.GrokAccess {
	s.grokMu.Lock()
	defer s.grokMu.Unlock()
	if s.grokByProfile == nil {
		s.grokByProfile = map[int64]agent.GrokAccess{}
	}
	if existing := s.grokByProfile[id]; existing != nil {
		if remember, ok := existing.(interface{ Remember(string) }); ok {
			remember.Remember(raw)
		}
		agent.BindGrokProxy(existing, proxy)
		return existing
	}
	var save func(context.Context, agent.GrokTokenBundle) error
	if s.m != nil && s.m.pg != nil {
		pg := s.m.pg
		save = func(_ context.Context, b agent.GrokTokenBundle) error {
			encoded, err := b.Marshal()
			if err != nil {
				return err
			}
			err = pg.SaveGrokOAuthBundle(id, encoded, b.Hint())
			if err != nil {
				log.Printf("[engine] grok oauth profile %d: refreshed sign-in was not stored", id)
			}
			return err
		}
	}
	access, err := agent.NewGrokAccess(raw, save)
	if err != nil {
		log.Printf("[engine] grok oauth profile %d has an unreadable sign-in", id)
		return nil
	}
	agent.BindGrokProxy(access, proxy)
	s.grokByProfile[id] = access
	return access
}

func (s *Server) dropGrokAccess(id int64) {
	s.grokMu.Lock()
	defer s.grokMu.Unlock()
	delete(s.grokByProfile, id)
}

func (s *Server) withGrokAccess(id int64, apiKey string, cfg agent.Config) agent.Config {
	if cfg.Format != agent.FormatGrokOAuth || strings.TrimSpace(apiKey) == "" {
		return cfg
	}
	if access := s.grokAccessFor(id, apiKey, cfg.Proxy); access != nil {
		cfg.GrokAccess = access
	}
	return cfg
}

func (s *Server) pgGrokDevice(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Proxy     string `json:"proxy"`
		ProfileID *int64 `json:"profile_id"`
	}
	if err := decode(w, r, &body); err != nil {
		writeErr(w, 400, err.Error())
		return
	}
	// The edit form echoes the masked proxy. Use the proxy stored on that
	// profile, the same way model list and connection test do.
	if isMaskedSecret(body.Proxy) {
		if body.ProfileID == nil || s.m == nil || s.m.pg == nil {
			writeErr(w, 400, "proxy is a masked placeholder; enter the proxy or leave it empty")
			return
		}
		p, err := s.m.pg.ProfileByID(*body.ProfileID)
		if err != nil || p == nil {
			writeErr(w, 400, "proxy is a masked placeholder; enter the proxy or leave it empty")
			return
		}
		body.Proxy = p.Proxy
	}
	if p := strings.TrimSpace(body.Proxy); p != "" {
		if err := s.checkModelRoute(r.Context(), agent.Config{Proxy: p}); err != nil {
			writeErr(w, 400, err.Error())
			return
		}
	}
	client, err := agent.CurrentGrokOAuthClient().WithProxy(body.Proxy)
	if err != nil {
		writeErr(w, 400, err.Error())
		return
	}
	out, err := s.grokDeviceHub().start(r.Context(), client)
	if errors.Is(err, errGrokDeviceBusy) {
		writeErr(w, http.StatusTooManyRequests, err.Error())
		return
	}
	if err != nil {
		writeErr(w, 400, err.Error())
		return
	}
	writeJSON(w, 200, out)
}

func (s *Server) pgGrokPoll(w http.ResponseWriter, r *http.Request) {
	var body struct {
		SessionID string `json:"session_id"`
	}
	if err := decode(w, r, &body); err != nil {
		writeErr(w, 400, err.Error())
		return
	}
	id := strings.TrimSpace(body.SessionID)
	if id == "" {
		writeErr(w, 400, "sign-in session expired or unknown")
		return
	}
	status, email, interval, err := s.grokDeviceHub().poll(r.Context(), id)
	if err != nil {
		writeErr(w, 400, err.Error())
		return
	}
	out := map[string]any{"status": status}
	if email != "" && status == "complete" {
		out["email"] = email
	}
	if interval > 0 {
		secs := int(interval.Seconds())
		if secs < 1 {
			secs = 1
		}
		out["interval"] = secs
	}
	writeJSON(w, 200, out)
}
