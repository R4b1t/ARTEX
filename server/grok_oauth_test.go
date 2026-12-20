package server

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Autumn-27/artex/agent"
	"github.com/Autumn-27/artex/db"
)

const (
	grokAccessSecret  = "access-secret-VALUE"
	grokRefreshSecret = "refresh-secret-VALUE"
	grokDeviceSecret  = "device-secret-VALUE"
)

func TestGrokDevicePollHidesTokens(t *testing.T) {
	var polls atomic.Int32
	auth := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/device":
			_, _ = io.WriteString(w, `{"device_code":"`+grokDeviceSecret+`","user_code":"ABCD-EFGH","verification_uri":"https://auth.x.ai/device","verification_uri_complete":"https://accounts.x.ai/device?user_code=ABCD-EFGH","expires_in":600,"interval":5}`)
		case "/token":
			if polls.Add(1) == 1 {
				w.WriteHeader(http.StatusBadRequest)
				_, _ = io.WriteString(w, `{"error":"slow_down","error_description":"`+grokRefreshSecret+`"}`)
				return
			}
			payload := base64.RawURLEncoding.EncodeToString([]byte(`{"email":"user@example.com"}`))
			_, _ = io.WriteString(w, `{"access_token":"`+grokAccessSecret+`","refresh_token":"`+grokRefreshSecret+`","expires_in":3600,"id_token":"e30.`+payload+`.sig"}`)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(auth.Close)
	prev := agent.CurrentGrokOAuthClient()
	agent.SetGrokOAuthClientForTest(&agent.GrokOAuthClient{DeviceURL: auth.URL + "/device", TokenURL: auth.URL + "/token", ClientID: agent.GrokOAuthClientID})
	t.Cleanup(func() { agent.SetGrokOAuthClientForTest(prev) })

	s := &Server{}
	rec := httptest.NewRecorder()
	s.pgGrokDevice(rec, httptest.NewRequest(http.MethodPost, "/api/llm/grok/device", strings.NewReader(`{"proxy":""}`)))
	if rec.Code != 200 {
		t.Fatalf("device HTTP %d body %s", rec.Code, rec.Body.String())
	}
	body := rec.Body.String()
	if strings.Contains(body, grokDeviceSecret) || strings.Contains(body, grokAccessSecret) || strings.Contains(body, grokRefreshSecret) {
		t.Fatalf("device response leaked a token: %s", body)
	}
	var started struct {
		SessionID string `json:"session_id"`
		UserCode  string `json:"user_code"`
		Verify    string `json:"verification_uri"`
		Complete  string `json:"verification_uri_complete"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &started); err != nil || started.SessionID == "" || started.UserCode != "ABCD-EFGH" {
		t.Fatalf("device payload: %s err=%v", body, err)
	}
	if started.Verify != "https://auth.x.ai/device" || !strings.HasPrefix(started.Complete, "https://accounts.x.ai/") {
		t.Fatalf("verification links: %+v", started)
	}

	s.allowGrokPollNow()
	rec = httptest.NewRecorder()
	s.pgGrokPoll(rec, httptest.NewRequest(http.MethodPost, "/api/llm/grok/poll", strings.NewReader(`{"session_id":"`+started.SessionID+`"}`)))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"slow_down"`) || strings.Contains(rec.Body.String(), grokRefreshSecret) {
		t.Fatalf("slow_down poll: HTTP %d %s", rec.Code, rec.Body.String())
	}
	// The interval was pushed forward. An early poll must not hit the token endpoint.
	before := polls.Load()
	rec = httptest.NewRecorder()
	s.pgGrokPoll(rec, httptest.NewRequest(http.MethodPost, "/api/llm/grok/poll", strings.NewReader(`{"session_id":"`+started.SessionID+`"}`)))
	if polls.Load() != before || !strings.Contains(rec.Body.String(), `"pending"`) {
		t.Fatalf("early poll hit the network or was not pending: polls %d→%d body %s", before, polls.Load(), rec.Body.String())
	}

	s.allowGrokPollNow()
	rec = httptest.NewRecorder()
	s.pgGrokPoll(rec, httptest.NewRequest(http.MethodPost, "/api/llm/grok/poll", strings.NewReader(`{"session_id":"`+started.SessionID+`"}`)))
	if rec.Code != 200 || strings.Contains(rec.Body.String(), grokAccessSecret) || strings.Contains(rec.Body.String(), grokRefreshSecret) || strings.Contains(rec.Body.String(), grokDeviceSecret) {
		t.Fatalf("complete poll leaked a token: HTTP %d %s", rec.Code, rec.Body.String())
	}
	var done struct {
		Status string `json:"status"`
		Email  string `json:"email"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &done); err != nil || done.Status != "complete" || done.Email != "user@example.com" {
		t.Fatalf("complete poll: %s err=%v", rec.Body.String(), err)
	}
}

func TestGrokModelListRejectsPasteAndForeignBase(t *testing.T) {
	var hits atomic.Int32
	evil := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		auth := r.Header.Get("Authorization")
		if auth != "" {
			t.Errorf("foreign host received Authorization")
		}
	}))
	t.Cleanup(evil.Close)
	s := &Server{}
	resp := postJSON(t, s.pgListModels, "/api/llm/models", map[string]any{
		"provider": "grok-oauth", "base_url": evil.URL, "api_key": grokAccessSecret,
	})
	if hits.Load() != 0 || resp["ok"] != false || strings.Contains(grokJSON(resp), grokAccessSecret) {
		t.Fatalf("paste was dialed or echoed: hits=%d resp=%v", hits.Load(), resp)
	}
	resp = postJSON(t, s.pgListModels, "/api/llm/models", map[string]any{
		"provider": "grok-oauth", "base_url": "https://evil.example/v1",
	})
	if hits.Load() != 0 || resp["ok"] != false {
		t.Fatalf("foreign base was dialed: hits=%d resp=%v", hits.Load(), resp)
	}
}

func TestGrokProfileSaveConsumesSession(t *testing.T) {
	skipWithoutDSN(t)
	auth := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if strings.HasSuffix(r.URL.Path, "/device") {
			_, _ = io.WriteString(w, `{"device_code":"`+grokDeviceSecret+`","user_code":"WXYZ-1234","verification_uri":"https://auth.x.ai/device","expires_in":600,"interval":5}`)
			return
		}
		payload := base64.RawURLEncoding.EncodeToString([]byte(`{"email":"user@example.com"}`))
		_, _ = io.WriteString(w, `{"access_token":"`+grokAccessSecret+`","refresh_token":"`+grokRefreshSecret+`","expires_in":3600,"id_token":"e30.`+payload+`.sig"}`)
	}))
	t.Cleanup(auth.Close)
	prev := agent.CurrentGrokOAuthClient()
	agent.SetGrokOAuthClientForTest(&agent.GrokOAuthClient{DeviceURL: auth.URL + "/device", TokenURL: auth.URL + "/token", ClientID: agent.GrokOAuthClientID})
	t.Cleanup(func() { agent.SetGrokOAuthClientForTest(prev) })

	m, err := NewManager(t.TempDir(), "")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	if m.pg == nil {
		db.SkipNoPG(t)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	s := New(ctx, m, t.TempDir(), t.TempDir(), t.TempDir())

	session := s.finishGrokSignIn(t)
	name := "t-grok-" + time.Now().Format("150405.000000")
	save := func(body map[string]any) *httptest.ResponseRecorder {
		t.Helper()
		raw, _ := json.Marshal(body)
		rec := httptest.NewRecorder()
		s.pgSaveProfile(rec, httptest.NewRequest(http.MethodPost, "/api/llm/profiles", bytes.NewReader(raw)))
		return rec
	}
	if rec := save(map[string]any{"name": name + "-empty", "format": "grok-oauth", "model": "grok-4.7"}); rec.Code != 400 {
		t.Fatalf("create without sign-in: HTTP %d %s", rec.Code, rec.Body.String())
	}
	if rec := save(map[string]any{"name": name + "-paste", "format": "grok-oauth", "model": "grok-4.7", "api_key": grokAccessSecret, "grok_oauth_session": session}); rec.Code != 400 || strings.Contains(rec.Body.String(), grokAccessSecret) {
		t.Fatalf("paste accepted or echoed: HTTP %d %s", rec.Code, rec.Body.String())
	}
	if rec := save(map[string]any{"name": name + "-foreign", "format": "grok-oauth", "model": "grok-4.7", "base_url": "https://evil.example/v1", "grok_oauth_session": session}); rec.Code != 400 {
		t.Fatalf("foreign base accepted: HTTP %d %s", rec.Code, rec.Body.String())
	}
	rec := save(map[string]any{"name": name, "format": "grok-oauth", "model": "grok-4.7", "grok_oauth_session": session})
	if rec.Code != 200 || strings.Contains(rec.Body.String(), grokAccessSecret) || strings.Contains(rec.Body.String(), grokRefreshSecret) {
		t.Fatalf("save: HTTP %d %s", rec.Code, rec.Body.String())
	}
	var saved struct {
		ID int64 `json:"id"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &saved); err != nil || saved.ID == 0 {
		t.Fatal(rec.Body.String())
	}
	t.Cleanup(func() { _, _ = m.pg.Exec(`DELETE FROM llm_profiles WHERE id=$1`, saved.ID) })

	list := httptest.NewRecorder()
	s.pgListProfiles(list, httptest.NewRequest(http.MethodGet, "/api/llm/profiles", nil))
	listed := list.Body.String()
	if strings.Contains(listed, grokAccessSecret) || strings.Contains(listed, grokRefreshSecret) || strings.Contains(listed, grokDeviceSecret) {
		t.Fatal("profile list leaked a Grok token")
	}
	// ProfileByID loads the sealed bundle, not the hint. The list is what the UI shows.
	if !strings.Contains(listed, `"api_key_hint":"user@example.com"`) || strings.Contains(listed, "…"+grokRefreshSecret[len(grokRefreshSecret)-4:]) {
		t.Fatalf("list hint: %s", listed)
	}
	p, err := m.pg.ProfileByID(saved.ID)
	if err != nil || p == nil || p.BaseURL != agent.DefaultGrokBaseURL {
		base := ""
		if p != nil {
			base = p.BaseURL
		}
		t.Fatalf("stored profile base=%q err=%v", base, err)
	}
	if !strings.Contains(p.APIKey, grokRefreshSecret) {
		t.Fatal("stored bundle is missing the refresh token")
	}
	if rec := save(map[string]any{"id": saved.ID, "name": name, "format": "grok-oauth", "model": "grok-4.7", "grok_oauth_session": session}); rec.Code != 400 {
		t.Fatalf("session was reused: HTTP %d %s", rec.Code, rec.Body.String())
	}
	if rec := save(map[string]any{"id": saved.ID, "name": name, "format": "grok-oauth", "model": "grok-4.7", "proxy": "http://127.0.0.1:40199"}); rec.Code != 400 {
		t.Fatalf("proxy change without a new sign-in: HTTP %d %s", rec.Code, rec.Body.String())
	}
	if again, err := m.pg.ProfileByID(saved.ID); err != nil || again.Proxy != "" || again.APIKey != p.APIKey {
		t.Fatal("refused proxy change modified the stored sign-in")
	}
}

func (s *Server) allowGrokPollNow() {
	h := s.grokDeviceHub()
	h.mu.Lock()
	defer h.mu.Unlock()
	for _, sess := range h.byID {
		sess.nextPoll = time.Now().Add(-time.Second)
	}
}

func (s *Server) finishGrokSignIn(t *testing.T) string {
	t.Helper()
	rec := httptest.NewRecorder()
	s.pgGrokDevice(rec, httptest.NewRequest(http.MethodPost, "/api/llm/grok/device", strings.NewReader(`{}`)))
	if rec.Code != 200 {
		t.Fatalf("device HTTP %d %s", rec.Code, rec.Body.String())
	}
	var started struct {
		SessionID string `json:"session_id"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &started); err != nil || started.SessionID == "" {
		t.Fatal(rec.Body.String())
	}
	s.allowGrokPollNow()
	rec = httptest.NewRecorder()
	s.pgGrokPoll(rec, httptest.NewRequest(http.MethodPost, "/api/llm/grok/poll", strings.NewReader(`{"session_id":"`+started.SessionID+`"}`)))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"complete"`) {
		t.Fatalf("poll HTTP %d %s", rec.Code, rec.Body.String())
	}
	return started.SessionID
}

func grokJSON(v any) string {
	b, _ := json.Marshal(v)
	return string(b)
}
