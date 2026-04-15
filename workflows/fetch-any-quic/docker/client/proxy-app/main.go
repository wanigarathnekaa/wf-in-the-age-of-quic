package main

import (
	"bufio"
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"fmt"
	"io"
	"log"
	"math/big"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/quic-go/quic-go"
	"github.com/quic-go/quic-go/http3"
)

// ---------------------------------------------------------------------------
// In-memory CA for MITM certificate generation
// ---------------------------------------------------------------------------

var (
	caKey     *ecdsa.PrivateKey
	caCert    *x509.Certificate
	certCache sync.Map // hostname -> *tls.Certificate
)

func initCA() error {
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return fmt.Errorf("generate CA key: %w", err)
	}
	caKey = key

	template := &x509.Certificate{
		SerialNumber: big.NewInt(1),
		Subject: pkix.Name{
			CommonName:   "WTF-PAD QUIC Proxy CA",
			Organization: []string{"Research"},
		},
		NotBefore:             time.Now().Add(-time.Hour),
		NotAfter:              time.Now().Add(365 * 24 * time.Hour),
		KeyUsage:              x509.KeyUsageCertSign | x509.KeyUsageCRLSign,
		BasicConstraintsValid: true,
		IsCA:                  true,
	}

	der, err := x509.CreateCertificate(rand.Reader, template, template, &key.PublicKey, key)
	if err != nil {
		return fmt.Errorf("create CA cert: %w", err)
	}

	caCert, err = x509.ParseCertificate(der)
	if err != nil {
		return fmt.Errorf("parse CA cert: %w", err)
	}

	log.Println("In-memory CA initialised.")
	return nil
}

func certForHost(hostname string) (*tls.Certificate, error) {
	if cached, ok := certCache.Load(hostname); ok {
		return cached.(*tls.Certificate), nil
	}

	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return nil, err
	}

	serial, _ := rand.Int(rand.Reader, new(big.Int).Lsh(big.NewInt(1), 128))
	template := &x509.Certificate{
		SerialNumber: serial,
		Subject:      pkix.Name{CommonName: hostname},
		DNSNames:     []string{hostname},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(24 * time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
	}
	if ip := net.ParseIP(hostname); ip != nil {
		template.IPAddresses = []net.IP{ip}
	}

	der, err := x509.CreateCertificate(rand.Reader, template, caCert, &key.PublicKey, caKey)
	if err != nil {
		return nil, err
	}

	cert := &tls.Certificate{
		Certificate: [][]byte{der, caCert.Raw},
		PrivateKey:  key,
	}
	certCache.Store(hostname, cert)
	return cert, nil
}

// ---------------------------------------------------------------------------
// MITM CONNECT handler with timeout and error resilience
// ---------------------------------------------------------------------------

const requestTimeout = 20 * time.Second

func handleConnect(w http.ResponseWriter, r *http.Request, h3 *http3.Transport) {
	targetHost := r.Host
	if !strings.Contains(targetHost, ":") {
		targetHost = targetHost + ":443"
	}

	hostname := targetHost
	if h, _, err := net.SplitHostPort(targetHost); err == nil {
		hostname = h
	}

	log.Printf("[CONNECT] Target: %s", targetHost)

	// 1. Hijack the raw TCP connection
	hijacker, ok := w.(http.Hijacker)
	if !ok {
		http.Error(w, "hijacking not supported", http.StatusInternalServerError)
		return
	}
	clientConn, _, err := hijacker.Hijack()
	if err != nil {
		log.Printf("[CONNECT] Hijack failed: %v", err)
		return
	}
	defer clientConn.Close()

	// 2. Tell Chrome the tunnel is open
	if _, err := clientConn.Write([]byte("HTTP/1.1 200 Connection Established\r\n\r\n")); err != nil {
		log.Printf("[CONNECT] Failed to send 200: %v", err)
		return
	}

	// 3. Generate TLS cert and wrap the connection
	cert, err := certForHost(hostname)
	if err != nil {
		log.Printf("[CONNECT] Cert generation failed for %s: %v", hostname, err)
		return
	}

	tlsConn := tls.Server(clientConn, &tls.Config{
		Certificates: []tls.Certificate{*cert},
		NextProtos:   []string{"http/1.1"},
	})
	defer tlsConn.Close()

	if err := tlsConn.Handshake(); err != nil {
		log.Printf("[CONNECT] TLS handshake failed for %s: %v", hostname, err)
		return
	}

	// 4. Read HTTP/1.1 requests and forward via QUIC
	reader := bufio.NewReader(tlsConn)
	for {
		req, err := http.ReadRequest(reader)
		if err != nil {
			if err != io.EOF {
				log.Printf("[CONNECT] Read error (%s): %v", hostname, err)
			}
			return
		}

		// Prepare the request for HTTP/3 forwarding
		req.URL.Scheme = "https"
		if req.URL.Host == "" {
			req.URL.Host = targetHost
		}
		req.RequestURI = ""
		req.Header.Del("Proxy-Connection")

		// Add timeout context to prevent hanging on unresponsive QUIC endpoints
		ctx, cancel := context.WithTimeout(context.Background(), requestTimeout)
		req = req.WithContext(ctx)

		// 5. Forward via HTTP/3 (QUIC with WTF-PAD)
		resp, err := h3.RoundTrip(req)
		if err != nil {
			cancel()
			log.Printf("[CONNECT] QUIC error for %s: %v", req.URL, err)
			// Send 502 but DON'T close the tunnel - continue serving more requests
			errBody := []byte("502 Bad Gateway")
			errMsg := fmt.Sprintf("HTTP/1.1 502 Bad Gateway\r\nContent-Length: %d\r\nContent-Type: text/plain\r\n\r\n%s", len(errBody), errBody)
			tlsConn.Write([]byte(errMsg))
			continue // Keep the tunnel alive for other requests
		}

		// 6. Write the response back to Chrome as HTTP/1.1
		resp.Proto = "HTTP/1.1"
		resp.ProtoMajor = 1
		resp.ProtoMinor = 1

		if err := resp.Write(tlsConn); err != nil {
			resp.Body.Close()
			cancel()
			log.Printf("[CONNECT] Write error: %v", err)
			return
		}
		resp.Body.Close()
		cancel()
		log.Printf("[CONNECT] %d %s", resp.StatusCode, req.URL)
	}
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

func envFloat(key string, fallback float64) float64 {
	if v := os.Getenv(key); v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil {
			return f
		}
	}
	return fallback
}

func buildQUICConfig() *quic.Config {
	enabled := os.Getenv("WTFPAD_ENABLED") != "0"
	overhead := envFloat("WTFPAD_OVERHEAD", 0.1)
	randomized := os.Getenv("WTFPAD_RANDOMIZED") == "1"

	histogram := []time.Duration{
		10 * time.Millisecond, 25 * time.Millisecond,
		50 * time.Millisecond, 100 * time.Millisecond,
	}
	if h := os.Getenv("WTFPAD_HISTOGRAM"); h != "" {
		histogram = nil
		for _, s := range strings.Split(h, ",") {
			s = strings.TrimSpace(s)
			if ms, err := strconv.Atoi(s); err == nil {
				histogram = append(histogram, time.Duration(ms)*time.Millisecond)
			}
		}
	}

	return &quic.Config{
		EnableWTFPad:      enabled,
		WTFPadHistogram:   histogram,
		WTFPadMaxOverhead: overhead,
		WTFPadRandomized:  randomized,
	}
}

func main() {
	log.SetFlags(log.LstdFlags | log.Lmicroseconds)
	log.Println("Initializing WTF-PAD QUIC Proxy (MITM Mode)...")

	if err := initCA(); err != nil {
		log.Fatalf("CA init failed: %v", err)
	}

	// Build QUIC config from environment variables
	qcfg := buildQUICConfig()
	log.Printf("[Proxy] WTF-PAD config: enabled=%v overhead=%.0f%% randomized=%v histogram=%v",
		qcfg.EnableWTFPad, qcfg.WTFPadMaxOverhead*100, qcfg.WTFPadRandomized, qcfg.WTFPadHistogram)

	// Periodically log WTF-PAD stats for debugging
	go func() {
		for {
			time.Sleep(10 * time.Second)
			log.Printf("[WTF-PAD STATS] calls=%d sent=%d nilBuf=%d noHS=%d err=%d lastErr=%q",
				quic.WtfPadCallCount(), quic.WtfPadSendCount(), quic.WtfPadNilBufCount(), quic.WtfPadNoHandshake(), quic.WtfPadErrCount(), quic.WtfPadLastErr())
		}
	}()

	// HTTP/3 transport with WTF-PAD enabled
	h3 := &http3.Transport{
		TLSClientConfig: &tls.Config{
			InsecureSkipVerify: true,
		},
		QUICConfig: qcfg,
	}
	defer h3.Close()

	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodConnect {
			handleConnect(w, r, h3)
			return
		}

		// Plain HTTP proxy request
		r.URL.Scheme = "https"
		if r.URL.Host == "" {
			r.URL.Host = r.Host
		}
		r.RequestURI = ""
		r.Header.Del("Proxy-Connection")
		r.Header.Del("Connection")

		ctx, cancel := context.WithTimeout(context.Background(), requestTimeout)
		defer cancel()
		r = r.WithContext(ctx)

		resp, err := h3.RoundTrip(r)
		if err != nil {
			log.Printf("[Proxy] QUIC error for %s: %v", r.URL.String(), err)
			http.Error(w, "QUIC Proxy Error: "+err.Error(), 502)
			return
		}
		defer resp.Body.Close()

		for k, v := range resp.Header {
			w.Header()[k] = v
		}
		w.WriteHeader(resp.StatusCode)
		io.Copy(w, resp.Body)
	})

	addr := ":1337"
	log.Printf("Proxy listening on %s", addr)

	server := &http.Server{
		Addr:    addr,
		Handler: handler,
	}
	log.Fatal(server.ListenAndServe())
}
