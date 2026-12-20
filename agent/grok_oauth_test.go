package agent

import (
	"context"
	"encoding/base64"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Autumn-27/artex/llmpolicy"
)

func TestGrokConfigStaysComparable(t *testing.T) {
	if (Config{}) != (Config{}) {
		t.Fatal("zero Config must stay comparable")
	}
	access, err := NewGrokAccess(`{"access_token":"a","refresh_token":"r","expiry":"2099-01-01T00:00:00Z"}`, nil)
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{Format: FormatGrokOAuth, GrokAccess: access}
	if cfg != cfg {
		t.Fatal("a config must equal itself when it holds one Grok access pointer")
	}
}

func TestGrokConfigFromPinsBaseAndModel(t *testing.T) {
	const bundle = `{"access_token":"access-secret-VALUE","refresh_token":"refresh-secret-VALUE","expiry":"2099-01-01T00:00:00Z"}`
	cfg := ConfigFrom("grok-oauth", "", "", bundle, "")
	if cfg.Format != FormatGrokOAuth || cfg.Provider() != "grok-oauth" || !cfg.NeedsAPIKey() {
		t.Fatalf("format=%s provider=%s needsKey=%v", cfg.Format, cfg.Provider(), cfg.NeedsAPIKey())
	}
	if cfg.BaseURL != DefaultGrokBaseURL || cfg.Model != DefaultGrokModel {
		t.Fatalf("base=%q model=%q", cfg.BaseURL, cfg.Model)
	}
	foreign := ConfigFrom("grok-oauth", "grok-4.7", "https://evil.example/v1", bundle, "")
	if foreign.BaseURL == DefaultGrokBaseURL {
		t.Fatal("a foreign base URL was rewritten to the official proxy")
	}
	if _, err := foreign.NewProvider(); err == nil {
		t.Fatal("NewProvider accepted a foreign base URL")
	}
	if _, err := (Config{Format: FormatGrokOAuth, BaseURL: DefaultGrokBaseURL, Model: DefaultGrokModel}).NewProvider(); err == nil {
		t.Fatal("NewProvider accepted a profile with no sign-in")
	}
	ok, err := cfg.NewProvider()
	if err != nil || ok == nil {
		t.Fatal(err)
	}
}

func TestGrokFromEnvDoesNotInheritOpenAIKey(t *testing.T) {
	t.Setenv("ARTEX_LLM_PROVIDER", "grok-oauth")
	t.Setenv("OPENAI_API_KEY", "sk-should-not-inherit")
	t.Setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-inherit")
	t.Setenv("ARTEX_GROK_OAUTH_BUNDLE", "")
	t.Setenv("ARTEX_LLM_BASE_URL", "")
	if _, ok := FromEnv(); ok {
		t.Fatal("grok-oauth inherited a public provider key")
	}
	t.Setenv("ARTEX_LLM_BASE_URL", "https://evil.example/v1")
	t.Setenv("ARTEX_GROK_OAUTH_BUNDLE", `{"refresh_token":"r","access_token":"a","expiry":"2099-01-01T00:00:00Z"}`)
	if _, ok := FromEnv(); ok {
		t.Fatal("grok-oauth accepted a foreign base URL from the environment")
	}
}

func TestGrokDeviceAndRefreshHideTokens(t *testing.T) {
	const access = "access-secret-VALUE"
	const refresh = "refresh-secret-VALUE"
	var polls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		text := string(body)
		if strings.Contains(text, "client_secret") {
			t.Errorf("token request included a client secret")
		}
		if !strings.Contains(text, "client_id="+GrokOAuthClientID) || !strings.Contains(text, "referrer=grok-build") {
			t.Errorf("token request missing client id or referrer: %s", text)
		}
		switch r.URL.Path {
		case "/device":
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"device_code":"device-secret-VALUE","user_code":"ABCD-EFGH","verification_uri":"https://auth.x.ai/device","verification_uri_complete":"https://auth.x.ai/device?user_code=ABCD-EFGH","expires_in":600,"interval":5}`)
		case "/token":
			w.Header().Set("Content-Type", "application/json")
			if polls.Add(1) == 1 {
				w.WriteHeader(http.StatusBadRequest)
				_, _ = io.WriteString(w, `{"error":"authorization_pending","error_description":"`+refresh+`"}`)
				return
			}
			payload := base64.RawURLEncoding.EncodeToString([]byte(`{"email":"user@example.com"}`))
			_, _ = io.WriteString(w, `{"access_token":"`+access+`","refresh_token":"`+refresh+`","expires_in":3600,"id_token":"e30.`+payload+`.sig"}`)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	client := &GrokOAuthClient{HTTP: srv.Client(), DeviceURL: srv.URL + "/device", TokenURL: srv.URL + "/token", ClientID: GrokOAuthClientID}
	code, err := client.StartDevice(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if code.DeviceCode == "" || code.UserCode != "ABCD-EFGH" || code.VerificationURI != "https://auth.x.ai/device" {
		t.Fatalf("device code: %+v", code)
	}
	pending, err := client.Poll(context.Background(), code.DeviceCode)
	if err != nil || pending.Status != "pending" || strings.Contains(errString(err), refresh) {
		t.Fatalf("pending poll: %+v err=%v", pending, err)
	}
	done, err := client.Poll(context.Background(), code.DeviceCode)
	if err != nil || done.Status != "complete" || done.Bundle.AccessToken != access || done.Bundle.Email != "user@example.com" {
		t.Fatalf("complete poll: %+v err=%v", done, err)
	}

	evil := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, `{"device_code":"x","user_code":"ABCD","verification_uri":"https://evil.example/phish","expires_in":60,"interval":1}`)
	}))
	t.Cleanup(evil.Close)
	bad := &GrokOAuthClient{HTTP: evil.Client(), DeviceURL: evil.URL, TokenURL: evil.URL}
	if _, err := bad.StartDevice(context.Background()); err == nil || strings.Contains(err.Error(), "evil.example") {
		t.Fatalf("phishing link was accepted or echoed: %v", err)
	}
}

func TestGrokTransportSendsTokenOnlyToPinnedHost(t *testing.T) {
	const oldAccess = "old-access-secret"
	const newAccess = "access-secret-VALUE"
	const refresh = "refresh-secret-VALUE"
	auth := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if !strings.Contains(string(body), "refresh_token="+refresh) {
			t.Errorf("refresh did not send the refresh token")
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"access_token":"`+newAccess+`","refresh_token":"rotated-refresh-secret","expires_in":3600}`)
	}))
	t.Cleanup(auth.Close)
	prev := CurrentGrokOAuthClient()
	SetGrokOAuthClientForTest(&GrokOAuthClient{HTTP: auth.Client(), TokenURL: auth.URL, ClientID: GrokOAuthClientID})
	t.Cleanup(func() { SetGrokOAuthClientForTest(prev) })

	raw := `{"access_token":"` + oldAccess + `","refresh_token":"` + refresh + `","expiry":"2000-01-01T00:00:00Z","email":"user@example.com"}`
	access, err := NewGrokAccess(raw, nil)
	if err != nil {
		t.Fatal(err)
	}
	var saw []http.Header
	base := roundTripperFunc(func(req *http.Request) (*http.Response, error) {
		saw = append(saw, req.Header.Clone())
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader("{}")), Header: make(http.Header)}, nil
	})
	tr := &grokOAuthTransport{base: base, access: access}
	refused, err := tr.RoundTrip(httptest.NewRequest(http.MethodPost, "https://evil.example/v1/chat/completions", nil))
	if err == nil || refused != nil || len(saw) != 0 {
		t.Fatal("token was sent to a foreign host")
	}
	if _, err := tr.RoundTrip(httptest.NewRequest(http.MethodPost, "https://cli-chat-proxy.grok.com/v1/chat/completions", nil)); err != nil {
		t.Fatal(err)
	}
	if len(saw) != 1 {
		t.Fatalf("pinned host calls: %d", len(saw))
	}
	h := saw[0]
	if h.Get("Authorization") != "Bearer "+newAccess {
		t.Fatalf("authorization = %q", h.Get("Authorization"))
	}
	if h.Get(GrokTokenAuthHeader) != GrokTokenAuthValue || h.Get(GrokClientIDHeader) != GrokClientIDValue || h.Get(GrokClientVersionHeader) == "" {
		t.Fatalf("identity headers: %v", h)
	}
	for k, values := range h {
		joined := k + "=" + strings.Join(values, ",")
		if strings.Contains(joined, refresh) || strings.Contains(joined, oldAccess) || strings.Contains(joined, "rotated-refresh") {
			t.Fatalf("inference request carried a refresh token or the stale access token: %s", k)
		}
	}
	// A fresh access token is reused until it is inside the refresh window.
	if _, err := tr.RoundTrip(httptest.NewRequest(http.MethodPost, "https://cli-chat-proxy.grok.com/v1/chat/completions", nil)); err != nil {
		t.Fatal(err)
	}
	if got := saw[1].Get("Authorization"); got != "Bearer "+newAccess {
		t.Fatalf("second call authorization = %q", got)
	}
}

func TestGrokCachePolicyUsesChatCompletionsRules(t *testing.T) {
	cfg := ConfigFrom("grok-oauth", "", "", `{"access_token":"a","refresh_token":"r"}`, "")
	cfg.Options = llmpolicy.Options{PromptCacheKeyMode: llmpolicy.Session}
	policy, err := cfg.CachePolicy()
	if err != nil {
		t.Fatal(err)
	}
	if policy.Platform != "unknown" || policy.SessionHeader != "" || !policy.PromptCacheKey {
		t.Fatalf("policy = %+v", policy)
	}
}

func TestGrokRefreshUsesProfileProxy(t *testing.T) {
	var hits atomic.Int32
	auth := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"access_token":"access-secret-VALUE","expires_in":3600}`)
	}))
	t.Cleanup(auth.Close)
	prev := CurrentGrokOAuthClient()
	SetGrokOAuthClientForTest(&GrokOAuthClient{HTTP: auth.Client(), TokenURL: auth.URL, ClientID: GrokOAuthClientID})
	t.Cleanup(func() { SetGrokOAuthClientForTest(prev) })

	access, err := NewGrokAccess(`{"access_token":"old","refresh_token":"refresh-secret-VALUE","expiry":"2000-01-01T00:00:00Z"}`, nil)
	if err != nil {
		t.Fatal(err)
	}
	BindGrokProxy(access, "http://127.0.0.1:1")
	if _, err := access.AccessToken(context.Background()); err == nil || hits.Load() != 0 {
		t.Fatalf("refresh bypassed the profile proxy: err=%v hits=%d", err, hits.Load())
	}
}

func TestGrokRememberKeepsUnpersistedRefresh(t *testing.T) {
	access := &grokAccess{
		bundle:           GrokTokenBundle{AccessToken: "new", RefreshToken: "rotated", Expiry: time.Now().Add(time.Hour)},
		persistedRefresh: "old",
	}
	access.Remember(`{"access_token":"stale","refresh_token":"old","expiry":"2099-01-01T00:00:00Z"}`)
	access.mu.Lock()
	if access.bundle.RefreshToken != "rotated" {
		access.mu.Unlock()
		t.Fatalf("storage rolled the in-memory refresh back to %q", access.bundle.RefreshToken)
	}
	access.mu.Unlock()
	access.Remember(`{"access_token":"signed-in","refresh_token":"brand-new","expiry":"2099-01-01T00:00:00Z","email":"a@b.c"}`)
	access.mu.Lock()
	defer access.mu.Unlock()
	if access.bundle.RefreshToken != "brand-new" || access.persistedRefresh != "brand-new" {
		t.Fatalf("a new sign-in was not adopted: %+v persisted=%s", access.bundle, access.persistedRefresh)
	}
}

func errString(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}
