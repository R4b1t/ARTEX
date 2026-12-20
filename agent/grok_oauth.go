// Grok OAuth signs a profile in with a Grok subscription (the public Grok CLI
// client) and calls the official CLI proxy. It is not an xAI API key: a token
// from this flow sent to api.x.ai spends metered credits and can 402.
//
// The access token and refresh token never leave the server. Callers persist
// the bundle in the profile secret. Inference attaches the access token only
// when the request host is cli-chat-proxy.grok.com, and neither the token
// request nor the inference client follows a redirect.
package agent

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/Autumn-27/norma/llm"
)

const FormatGrokOAuth llm.Format = "grok-oauth"

// DefaultGrokBaseURL is the only inference origin a Grok OAuth profile may call.
// The provider appends /chat/completions.
const DefaultGrokBaseURL = "https://cli-chat-proxy.grok.com/v1"

// DefaultGrokModel is used when a Grok OAuth profile leaves the model empty.
const DefaultGrokModel = "grok-4.7"

const (
	grokProxyHost = "cli-chat-proxy.grok.com"
	// Public Grok CLI client. xAI allowlists this client only; a self-registered
	// client is rejected. The consent screen therefore says Grok Build.
	GrokOAuthClientID = "b1a00492-073a-47ea-816f-4c329264a828"
	grokOAuthScope    = "openid profile email offline_access grok-cli:access api:access"
	grokOAuthReferrer = "grok-build"
	grokDeviceURL     = "https://auth.x.ai/oauth2/device/code"
	grokTokenURL      = "https://auth.x.ai/oauth2/token"

	// defaultGrokClientVersion matches @xai-official/grok 1.0.106. The CLI proxy
	// answers 426 when x-grok-client-version is missing or older than a current
	// CLI. ARTEX_GROK_CLIENT_VERSION overrides it.
	defaultGrokClientVersion = "1.0.106"

	GrokTokenAuthHeader     = "X-XAI-Token-Auth"
	GrokTokenAuthValue      = "xai-grok-cli"
	GrokClientIDHeader      = "x-grok-client-identifier"
	GrokClientIDValue       = "grok-shell"
	GrokClientVersionHeader = "x-grok-client-version"

	// grokPlaceholderKey is what the OpenAI SDK sends as a bearer. The transport
	// replaces it with the access token, and only on the pinned host. An empty
	// key would make the SDK fall back to OPENAI_API_KEY.
	grokPlaceholderKey = "grok-oauth"
	grokRefreshSkew    = 5 * time.Minute
)

// GrokAccess supplies the short-lived access token for one profile. It is an
// interface, not a func field, so Config stays comparable: applyLLM treats two
// configs as the same provider only when every field, this one included, is
// equal. Both loaders must therefore hand out the same pointer.
type GrokAccess interface {
	AccessToken(ctx context.Context) (string, error)
}

// GrokTokenBundle is the secret stored for a Grok OAuth profile. It is sealed
// in api_key. It is never returned to the browser and never sent as a bearer.
type GrokTokenBundle struct {
	RefreshToken string    `json:"refresh_token,omitempty"`
	AccessToken  string    `json:"access_token,omitempty"`
	Expiry       time.Time `json:"expiry,omitempty"`
	Email        string    `json:"email,omitempty"`
}

// Hint is the only part of a bundle that may be shown. An unverified email
// claim, or "Grok" when there is none. Never a token.
func (b GrokTokenBundle) Hint() string {
	return grokEmailHint(b.Email)
}

// Marshal encodes the bundle for sealing. An empty bundle is refused.
func (b GrokTokenBundle) Marshal() (string, error) {
	if strings.TrimSpace(b.AccessToken) == "" && strings.TrimSpace(b.RefreshToken) == "" {
		return "", errors.New("grok oauth: empty sign-in")
	}
	raw, err := json.Marshal(b)
	if err != nil {
		return "", err
	}
	return string(raw), nil
}

// ParseGrokBundle reads a sealed bundle. A raw API key is not a bundle.
func ParseGrokBundle(raw string) (GrokTokenBundle, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" || !strings.HasPrefix(raw, "{") {
		return GrokTokenBundle{}, errors.New("grok oauth: sign in with Grok before using this profile")
	}
	var b GrokTokenBundle
	if err := json.Unmarshal([]byte(raw), &b); err != nil {
		return GrokTokenBundle{}, errors.New("grok oauth: stored sign-in could not be read")
	}
	b.AccessToken = strings.TrimSpace(b.AccessToken)
	b.RefreshToken = strings.TrimSpace(b.RefreshToken)
	b.Email = grokEmailHint(b.Email)
	if b.Email == "Grok" {
		b.Email = ""
	}
	if b.AccessToken == "" && b.RefreshToken == "" {
		return GrokTokenBundle{}, errors.New("grok oauth: stored sign-in has no token")
	}
	return b, nil
}

func grokEmailHint(email string) string {
	email = strings.TrimSpace(email)
	if email == "" || len(email) > 254 || strings.ContainsAny(email, " \t\r\n") || !strings.Contains(email, "@") {
		return "Grok"
	}
	return email
}

// NormalizeGrokBaseURL accepts only the official CLI proxy. An empty value
// becomes that proxy. Any other host is refused so a saved bearer cannot be
// pointed at an attacker.
func NormalizeGrokBaseURL(raw string) (string, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return DefaultGrokBaseURL, nil
	}
	raw = strings.TrimRight(raw, "/")
	raw = strings.TrimSuffix(raw, "/chat/completions")
	raw = strings.TrimSuffix(raw, "/responses")
	raw = strings.TrimRight(raw, "/")
	u, err := url.Parse(raw)
	if err != nil || u.Hostname() == "" || !strings.EqualFold(u.Scheme, "https") || u.User != nil {
		return "", errors.New("grok oauth: base URL must be https://cli-chat-proxy.grok.com/v1")
	}
	if !strings.EqualFold(u.Hostname(), grokProxyHost) || (u.Port() != "" && u.Port() != "443") {
		return "", errors.New("grok oauth: base URL must be https://cli-chat-proxy.grok.com/v1")
	}
	path := strings.TrimRight(u.EscapedPath(), "/")
	if path != "" && path != "/v1" {
		return "", errors.New("grok oauth: base URL must be https://cli-chat-proxy.grok.com/v1")
	}
	return DefaultGrokBaseURL, nil
}

// GrokClientVersion is the x-grok-client-version sent to the CLI proxy.
func GrokClientVersion() string {
	v := strings.TrimSpace(os.Getenv("ARTEX_GROK_CLIENT_VERSION"))
	if v == "" || len(v) > 32 || strings.ContainsAny(v, " \t\r\n") {
		return defaultGrokClientVersion
	}
	for _, r := range v {
		if r < 0x20 || r > 0x7e {
			return defaultGrokClientVersion
		}
	}
	return v
}

// ApplyGrokHeaders sets the bearer and the CLI identity headers. Call it only
// after the request host has been checked.
func ApplyGrokHeaders(h http.Header, accessToken string) {
	h.Set("Authorization", "Bearer "+accessToken)
	h.Set(GrokTokenAuthHeader, GrokTokenAuthValue)
	h.Set(GrokClientIDHeader, GrokClientIDValue)
	h.Set(GrokClientVersionHeader, GrokClientVersion())
}

// GrokOAuthClient talks to the authorization server. DeviceURL and TokenURL are
// the official endpoints except in tests, which replace the whole client.
type GrokOAuthClient struct {
	HTTP      *http.Client
	DeviceURL string
	TokenURL  string
	ClientID  string
}

var (
	grokClientMu       sync.Mutex
	grokClientOverride *GrokOAuthClient
	defaultGrokClient  = &GrokOAuthClient{
		DeviceURL: grokDeviceURL,
		TokenURL:  grokTokenURL,
		ClientID:  GrokOAuthClientID,
	}
)

// CurrentGrokOAuthClient is the client device, poll, and refresh use.
func CurrentGrokOAuthClient() *GrokOAuthClient {
	grokClientMu.Lock()
	defer grokClientMu.Unlock()
	if grokClientOverride != nil {
		return grokClientOverride
	}
	return defaultGrokClient
}

// SetGrokOAuthClientForTest points device and token calls at a fake server.
// Pass nil to restore the official client. Tests must not run this in parallel.
func SetGrokOAuthClientForTest(c *GrokOAuthClient) {
	grokClientMu.Lock()
	grokClientOverride = c
	grokClientMu.Unlock()
}

// WithProxy returns a client that uses proxy for the authorization server.
// An empty proxy is a direct connection and does not consult HTTP_PROXY.
// The device and token URLs are unchanged.
func (c *GrokOAuthClient) WithProxy(proxy string) (*GrokOAuthClient, error) {
	if c == nil {
		c = defaultGrokClient
	}
	hc, err := grokOAuthHTTPClient(proxy)
	if err != nil {
		return nil, err
	}
	cp := *c
	cp.HTTP = hc
	return &cp, nil
}

func grokOAuthHTTPClient(proxy string) (*http.Client, error) {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.Proxy = nil
	proxy = strings.TrimSpace(proxy)
	if proxy != "" {
		proxyURL, err := url.Parse(proxy)
		if err != nil {
			return nil, errors.New("grok oauth: proxy address is not a valid URL")
		}
		switch proxyURL.Scheme {
		case "http", "https", "socks5":
		case "":
			return nil, errors.New("grok oauth: proxy address is missing a scheme (use http://, https://, or socks5://)")
		default:
			return nil, errors.New("grok oauth: unsupported proxy scheme (use http, https, or socks5)")
		}
		if proxyURL.Host == "" {
			return nil, errors.New("grok oauth: proxy address is missing a host")
		}
		transport.Proxy = http.ProxyURL(proxyURL)
	}
	return &http.Client{
		Timeout:   20 * time.Second,
		Transport: transport,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}, nil
}

func (c *GrokOAuthClient) httpClient() *http.Client {
	if c != nil && c.HTTP != nil {
		return c.HTTP
	}
	hc, err := grokOAuthHTTPClient("")
	if err != nil {
		return &http.Client{Timeout: 20 * time.Second}
	}
	return hc
}

func (c *GrokOAuthClient) endpoint(kind string) string {
	if c == nil {
		c = defaultGrokClient
	}
	if kind == "device" && strings.TrimSpace(c.DeviceURL) != "" {
		return c.DeviceURL
	}
	if kind == "token" && strings.TrimSpace(c.TokenURL) != "" {
		return c.TokenURL
	}
	if kind == "device" {
		return grokDeviceURL
	}
	return grokTokenURL
}

func (c *GrokOAuthClient) clientID() string {
	if c != nil && strings.TrimSpace(c.ClientID) != "" {
		return c.ClientID
	}
	return GrokOAuthClientID
}

// GrokDeviceCode is a device-authorization grant. DeviceCode stays on the
// server; the browser is shown only the user code and the allowlisted link.
type GrokDeviceCode struct {
	DeviceCode              string
	UserCode                string
	VerificationURI         string
	VerificationURIComplete string
	Interval                time.Duration
	ExpiresIn               time.Duration
}

// GrokPollStatus is one device-code poll. Status is pending, slow_down,
// complete, expired, or denied. Bundle is set only for complete.
type GrokPollStatus struct {
	Status string
	Bundle GrokTokenBundle
}

// StartDevice requests a device code. A verification link whose host is not
// auth.x.ai or accounts.x.ai is refused so the UI cannot be sent to a
// phishing page.
func (c *GrokOAuthClient) StartDevice(ctx context.Context) (GrokDeviceCode, error) {
	form := url.Values{}
	form.Set("client_id", c.clientID())
	form.Set("scope", grokOAuthScope)
	form.Set("referrer", grokOAuthReferrer)
	body, status, err := c.postForm(ctx, c.endpoint("device"), form)
	if err != nil {
		return GrokDeviceCode{}, err
	}
	var resp struct {
		DeviceCode              string `json:"device_code"`
		UserCode                string `json:"user_code"`
		VerificationURI         string `json:"verification_uri"`
		VerificationURL         string `json:"verification_url"`
		VerificationURIComplete string `json:"verification_uri_complete"`
		VerificationURLComplete string `json:"verification_url_complete"`
		ExpiresIn               int    `json:"expires_in"`
		Interval                int    `json:"interval"`
		Error                   string `json:"error"`
	}
	if err := json.Unmarshal(body, &resp); err != nil || status < 200 || status >= 300 || resp.Error != "" {
		return GrokDeviceCode{}, errors.New("grok oauth: could not start sign-in")
	}
	verify := firstNonEmpty(resp.VerificationURI, resp.VerificationURL)
	if err := allowGrokAuthURL(verify); err != nil {
		return GrokDeviceCode{}, err
	}
	complete := firstNonEmpty(resp.VerificationURIComplete, resp.VerificationURLComplete)
	if allowGrokAuthURL(complete) != nil {
		complete = ""
	}
	if !printableUserCode(resp.UserCode) || strings.TrimSpace(resp.DeviceCode) == "" {
		return GrokDeviceCode{}, errors.New("grok oauth: could not start sign-in")
	}
	interval := time.Duration(resp.Interval) * time.Second
	if interval <= 0 {
		interval = 5 * time.Second
	}
	if interval > time.Minute {
		interval = time.Minute
	}
	expires := time.Duration(resp.ExpiresIn) * time.Second
	if expires <= 0 || expires > 15*time.Minute {
		expires = 15 * time.Minute
	}
	return GrokDeviceCode{
		DeviceCode:              resp.DeviceCode,
		UserCode:                resp.UserCode,
		VerificationURI:         verify,
		VerificationURIComplete: complete,
		Interval:                interval,
		ExpiresIn:               expires,
	}, nil
}

// Poll exchanges a device code once. It does not sleep; the caller honors the
// interval so a slow_down cannot be skipped by polling early.
func (c *GrokOAuthClient) Poll(ctx context.Context, deviceCode string) (GrokPollStatus, error) {
	form := url.Values{}
	form.Set("grant_type", "urn:ietf:params:oauth:grant-type:device_code")
	form.Set("device_code", deviceCode)
	form.Set("client_id", c.clientID())
	form.Set("referrer", grokOAuthReferrer)
	return c.tokenCall(ctx, form, "")
}

// Refresh exchanges a refresh token. The previous refresh token may be
// single-use; callers must persist the returned bundle before the next refresh.
func (c *GrokOAuthClient) Refresh(ctx context.Context, refreshToken string) (GrokTokenBundle, error) {
	form := url.Values{}
	form.Set("grant_type", "refresh_token")
	form.Set("refresh_token", refreshToken)
	form.Set("client_id", c.clientID())
	form.Set("referrer", grokOAuthReferrer)
	st, err := c.tokenCall(ctx, form, refreshToken)
	if err != nil {
		return GrokTokenBundle{}, err
	}
	if st.Status != "complete" {
		return GrokTokenBundle{}, errors.New("grok oauth: sign in again")
	}
	return st.Bundle, nil
}

func (c *GrokOAuthClient) tokenCall(ctx context.Context, form url.Values, previousRefresh string) (GrokPollStatus, error) {
	body, status, err := c.postForm(ctx, c.endpoint("token"), form)
	if err != nil {
		return GrokPollStatus{}, err
	}
	var resp struct {
		AccessToken  string `json:"access_token"`
		RefreshToken string `json:"refresh_token"`
		ExpiresIn    int    `json:"expires_in"`
		IDToken      string `json:"id_token"`
		Error        string `json:"error"`
	}
	if err := json.Unmarshal(body, &resp); err != nil {
		return GrokPollStatus{}, errors.New("grok oauth: authorization server rejected the request")
	}
	switch resp.Error {
	case "":
	case "authorization_pending":
		return GrokPollStatus{Status: "pending"}, nil
	case "slow_down":
		return GrokPollStatus{Status: "slow_down"}, nil
	case "expired_token":
		return GrokPollStatus{Status: "expired"}, nil
	case "access_denied":
		return GrokPollStatus{Status: "denied"}, nil
	default:
		return GrokPollStatus{}, errors.New("grok oauth: authorization server rejected the request")
	}
	if status < 200 || status >= 300 || strings.TrimSpace(resp.AccessToken) == "" {
		return GrokPollStatus{}, errors.New("grok oauth: authorization server rejected the request")
	}
	refresh := strings.TrimSpace(resp.RefreshToken)
	if refresh == "" {
		refresh = previousRefresh
	}
	expiresIn := resp.ExpiresIn
	if expiresIn <= 0 {
		expiresIn = 3600
	}
	return GrokPollStatus{Status: "complete", Bundle: GrokTokenBundle{
		AccessToken:  strings.TrimSpace(resp.AccessToken),
		RefreshToken: refresh,
		Expiry:       time.Now().Add(time.Duration(expiresIn) * time.Second),
		Email:        emailFromIDToken(resp.IDToken),
	}}, nil
}

func (c *GrokOAuthClient) postForm(ctx context.Context, endpoint string, form url.Values) ([]byte, int, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, strings.NewReader(form.Encode()))
	if err != nil {
		return nil, 0, errors.New("grok oauth: could not reach the authorization server")
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("Accept", "application/json")
	resp, err := c.httpClient().Do(req)
	if err != nil {
		return nil, 0, errors.New("grok oauth: could not reach the authorization server")
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 300 && resp.StatusCode < 400 {
		return nil, resp.StatusCode, errors.New("grok oauth: authorization server redirected the request")
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<16))
	if err != nil {
		return nil, resp.StatusCode, errors.New("grok oauth: could not reach the authorization server")
	}
	return body, resp.StatusCode, nil
}

func allowGrokAuthURL(raw string) error {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return errors.New("grok oauth: sign-in link was refused")
	}
	u, err := url.Parse(raw)
	if err != nil || u.User != nil || !strings.EqualFold(u.Scheme, "https") {
		return errors.New("grok oauth: sign-in link was refused")
	}
	switch strings.ToLower(u.Hostname()) {
	case "auth.x.ai", "accounts.x.ai":
	default:
		return errors.New("grok oauth: sign-in link was refused")
	}
	if u.Port() != "" && u.Port() != "443" {
		return errors.New("grok oauth: sign-in link was refused")
	}
	return nil
}

func printableUserCode(code string) bool {
	code = strings.TrimSpace(code)
	if code == "" || len(code) > 64 {
		return false
	}
	for _, r := range code {
		if r < 0x20 || r > 0x7e || r == ' ' {
			return false
		}
	}
	return true
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if strings.TrimSpace(v) != "" {
			return strings.TrimSpace(v)
		}
	}
	return ""
}

// emailFromIDToken reads the email claim from a JWT payload. The signature is
// not checked; the value is a display hint only.
func emailFromIDToken(idToken string) string {
	parts := strings.Split(idToken, ".")
	if len(parts) < 2 {
		return ""
	}
	raw, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil {
		raw, err = base64.URLEncoding.DecodeString(parts[1])
		if err != nil {
			return ""
		}
	}
	var claims struct {
		Email string `json:"email"`
	}
	if json.Unmarshal(raw, &claims) != nil {
		return ""
	}
	hint := grokEmailHint(claims.Email)
	if hint == "Grok" {
		return ""
	}
	return hint
}

// grokAccess refreshes one bundle. save persists a rotated refresh token.
// A nil save (the environment path) keeps the rotation in memory only; it is
// lost when the process exits.
type grokAccess struct {
	mu               sync.Mutex
	bundle           GrokTokenBundle
	persistedRefresh string
	proxy            string
	save             func(context.Context, GrokTokenBundle) error
}

// NewGrokAccess parses raw and, when the access token is inside five minutes
// of expiry, refreshes it on the next AccessToken call. save may be nil.
func NewGrokAccess(raw string, save func(context.Context, GrokTokenBundle) error) (GrokAccess, error) {
	b, err := ParseGrokBundle(raw)
	if err != nil {
		return nil, err
	}
	return &grokAccess{bundle: b, persistedRefresh: b.RefreshToken, save: save}, nil
}

// BindGrokProxy sets the proxy used when this sign-in is refreshed. An empty
// proxy is a direct connection. Inference already uses the profile proxy; the
// refresh must use the same one, or a rotated token would bypass it.
func BindGrokProxy(access GrokAccess, proxy string) {
	a, ok := access.(*grokAccess)
	if !ok || a == nil {
		return
	}
	a.mu.Lock()
	a.proxy = strings.TrimSpace(proxy)
	a.mu.Unlock()
}

// Remember adopts a bundle loaded from storage. A refresh this process already
// performed is kept when storage still has the previous grant. A different
// grant (the operator signed in again) replaces it.
func (a *grokAccess) Remember(raw string) {
	next, err := ParseGrokBundle(raw)
	if err != nil {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if next.RefreshToken == a.persistedRefresh {
		if a.bundle.Expiry.After(next.Expiry) || (a.bundle.RefreshToken != "" && a.bundle.RefreshToken != next.RefreshToken) {
			return
		}
		a.bundle = next
		return
	}
	a.bundle = next
	a.persistedRefresh = next.RefreshToken
}

func (a *grokAccess) AccessToken(ctx context.Context) (string, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.bundle.AccessToken != "" && time.Until(a.bundle.Expiry) > grokRefreshSkew {
		return a.bundle.AccessToken, nil
	}
	if a.bundle.RefreshToken == "" {
		return "", errors.New("grok oauth: sign in again")
	}
	client := CurrentGrokOAuthClient()
	if a.proxy != "" {
		proxied, err := client.WithProxy(a.proxy)
		if err != nil {
			return "", err
		}
		client = proxied
	}
	next, err := client.Refresh(ctx, a.bundle.RefreshToken)
	if err != nil {
		return "", err
	}
	if next.RefreshToken == "" {
		next.RefreshToken = a.bundle.RefreshToken
	}
	if next.Email == "" {
		next.Email = a.bundle.Email
	}
	a.bundle = next
	if a.save != nil {
		if err := a.save(ctx, next); err != nil {
			// The authorization server may already have rotated the refresh
			// token. Keep it in memory so this process can still call; a
			// restart needs a new sign-in if the write did not land.
			return next.AccessToken, nil
		}
		a.persistedRefresh = next.RefreshToken
	}
	return next.AccessToken, nil
}

// grokOAuthTransport attaches the access token only for the official CLI proxy.
type grokOAuthTransport struct {
	base   http.RoundTripper
	access GrokAccess
}

func (t *grokOAuthTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req == nil || req.URL == nil || !strings.EqualFold(req.URL.Scheme, "https") || !strings.EqualFold(req.URL.Hostname(), grokProxyHost) {
		host := ""
		if req != nil && req.URL != nil {
			host = req.URL.Hostname()
		}
		return nil, fmt.Errorf("grok oauth: refusing to send the access token to %s", host)
	}
	if t.access == nil {
		return nil, errors.New("grok oauth: sign in again")
	}
	tok, err := t.access.AccessToken(req.Context())
	if err != nil {
		return nil, err
	}
	if strings.TrimSpace(tok) == "" {
		return nil, errors.New("grok oauth: sign in again")
	}
	out := req.Clone(req.Context())
	ApplyGrokHeaders(out.Header, tok)
	base := t.base
	if base == nil {
		base = http.DefaultTransport
	}
	return base.RoundTrip(out)
}
