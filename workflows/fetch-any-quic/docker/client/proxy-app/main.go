package main

import (
	"bufio"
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
	certCache sync.Map // hostname → *tls.Certificate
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

// certForHost returns a TLS certificate for the given hostname, generating
// and caching one on the fly if necessary.  Chrome accepts it because of
// the --ignore-certificate-errors flag.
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
// MITM CONNECT handler
//
// Flow:
//   1. Hijack the raw TCP connection from Go's HTTP server.
//   2. Send "200 Connection Established" so Chrome thinks the tunnel is open.
//   3. Generate a TLS cert for the target host and wrap the connection in TLS
//      (Chrome accepts it because of --ignore-certificate-errors).
//   4. Read plain HTTP/1.1 requests from Chrome through the TLS tunnel.
//   5. Forward each request via HTTP/3 (QUIC + WTF-PAD) to the origin.
//   6. Write the HTTP/3 response back through the TLS tunnel as HTTP/1.1.
// ---------------------------------------------------------------------------

func handleConnect(w http.ResponseWriter, r *http.Request, h3 *http3.Transport) {
	targetHost := r.Host
	if !strings.Contains(targetHost, ":") {
		targetHost = targetHost + ":443"
	}

	hostname := targetHost
	if h, _, err := net.SplitHostPort(targetHost); err == nil {
		hostname = h
	}

	log.Printf("[CONNECT] Target: %s (hostname=%s)", targetHost, hostname)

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
		// Force HTTP/1.1 so we can use http.ReadRequest
		NextProtos: []string{"http/1.1"},
	})
	defer tlsConn.Close()

	if err := tlsConn.Handshake(); err != nil {
		log.Printf("[CONNECT] TLS handshake failed for %s: %v", hostname, err)
		return
	}
	log.Printf("[CONNECT] TLS established with Chrome for %s", hostname)

	// 4. Read HTTP/1.1 requests and forward via QUIC
	reader := bufio.NewReader(tlsConn)
	for {
		req, err := http.ReadRequest(reader)
		if err != nil {
			if err != io.EOF {
				log.Printf("[CONNECT] Read request error (%s): %v", hostname, err)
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

		log.Printf("[CONNECT] Forwarding via QUIC: %s %s", req.Method, req.URL)

		// 5. Forward via HTTP/3 (QUIC with WTF-PAD)
		resp, err := h3.RoundTrip(req)
		if err != nil {
			log.Printf("[CONNECT] QUIC error for %s: %v", req.URL, err)
			// Send 502 back through the TLS tunnel
			errMsg := fmt.Sprintf("HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
			tlsConn.Write([]byte(errMsg))
			return
		}

		// 6. Write the response back to Chrome
		if err := resp.Write(tlsConn); err != nil {
			resp.Body.Close()
			log.Printf("[CONNECT] Response write error: %v", err)
			return
		}
		resp.Body.Close()
		log.Printf("[CONNECT] Response %d for %s", resp.StatusCode, req.URL)
	}
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

func main() {
	log.SetFlags(log.LstdFlags | log.Lmicroseconds)
	log.Println("Initializing WTF-PAD QUIC Proxy (MITM Mode)...")

	// Initialise the in-memory CA for MITM certificate generation
	if err := initCA(); err != nil {
		log.Fatalf("CA init failed: %v", err)
	}

	// HTTP/3 transport with WTF-PAD enabled (via custom quic-go fork)
	h3 := &http3.Transport{
		TLSClientConfig: &tls.Config{
			InsecureSkipVerify: true,
		},
		QUICConfig: &quic.Config{
			EnableWTFPad:      true,
			WTFPadHistogram:   []time.Duration{10 * time.Millisecond, 25 * time.Millisecond, 50 * time.Millisecond, 100 * time.Millisecond},
			WTFPadMaxOverhead: 0.1,
		},
	}
	defer h3.Close()

	// Proxy handler
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		log.Printf("[Proxy] %s %s from %s", r.Method, r.URL.String(), r.RemoteAddr)

		// HTTPS requests come as CONNECT — hand off to the MITM handler
		if r.Method == http.MethodConnect {
			handleConnect(w, r, h3)
			return
		}

		// Plain HTTP proxy request — forward directly via QUIC
		r.URL.Scheme = "https"
		if r.URL.Host == "" {
			r.URL.Host = r.Host
		}
		r.RequestURI = ""
		r.Header.Del("Proxy-Connection")
		r.Header.Del("Connection")

		log.Printf("[Proxy] Forwarding to QUIC: %s", r.URL.String())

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
		log.Printf("[Proxy] Response %d for %s", resp.StatusCode, r.URL.String())
	})

	// Listen on all interfaces — no read/write timeouts because CONNECT
	// tunnels are long-lived.
	addr := ":1337"
	log.Printf("Proxy listening on %s", addr)

	server := &http.Server{
		Addr:    addr,
		Handler: handler,
	}
	log.Fatal(server.ListenAndServe())
}
