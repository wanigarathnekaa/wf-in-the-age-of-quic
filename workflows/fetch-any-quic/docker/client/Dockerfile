# Create an image for fetching websites.
# 
# Targeted for Ubuntu Server (x86_64).
# Wireguard is installed and managed by 'fetch-websites-wrapper'.

# ==========================================
# Base Image & WireGuard
# ==========================================
FROM python:3.7-slim-buster as wg-base

# FIX for Debian 10 EOL: Point repositories to the archive
RUN sed -i 's/deb.debian.org/archive.debian.org/g' /etc/apt/sources.list \
    && sed -i 's|security.debian.org/debian-security|archive.debian.org/debian-security|g' /etc/apt/sources.list \
    && sed -i '/buster-updates/d' /etc/apt/sources.list \
    && echo "deb http://archive.debian.org/debian buster-backports main" \
        > /etc/apt/sources.list.d/backports.list \
    && apt-get -qq update \
    && apt-mark hold nftables \
    && apt-get -qq install -y iptables iproute2 wireguard procps \
    && rm -rf /var/lib/apt/lists/*


# =================
# Install Chromium
# =================
FROM wg-base as chromium

RUN apt-get -qq update && apt-get -qq install -y \
            tcpdump \
            unzip gconf-service libasound2 libatk1.0-0 libc6 libcairo2 libcups2 \
            libdbus-1-3 libexpat1 libfontconfig1 libgcc1 libgconf-2-4 ethtool \
            libgdk-pixbuf2.0-0 libglib2.0-0 libgtk-3-0 libnspr4 libpango-1.0-0 \
            libpangocairo-1.0-0 libstdc++6 libx11-6 libx11-xcb1 libxcb1 \
            libxcomposite1 libxcursor1 libxdamage1 libxext6 libxfixes3 libxi6 \
            libxrandr2 libxrender1 libxrender1 libxss1 libxtst6 ca-certificates libgbm1 \
            fonts-liberation libappindicator1 libnss3 lsb-release xdg-utils wget \
        && rm -rf /var/lib/apt/lists/*

COPY Linux_x64_756066_chrome-linux.zip chrome-linux.zip
RUN unzip -q chrome-linux.zip \
        && rm chrome-linux.zip \
        && ln -s /chrome-linux/chrome /usr/local/bin/chrome


# =====================
# Install chromedriver
# =====================
FROM chromium as chromedriver

COPY Linux_x64_756066_chromedriver_linux64.zip chromedriver_linux64.zip
RUN unzip -q chromedriver_linux64.zip \
        && mv chromedriver_linux64/chromedriver /usr/local/bin \
        && rm chromedriver_linux64.zip \
        && rmdir chromedriver_linux64


# ==========================================
# Build Custom QUIC Proxy
# ==========================================
# We reuse the chromedriver stage to build Go, keeping layers cached
FROM chromedriver as go-builder

# 1. Install Go 1.23.0 (Linux AMD64)
RUN apt-get -qq update && apt-get -qq install -y curl \
    && curl -OL https://go.dev/dl/go1.23.0.linux-amd64.tar.gz \
    && tar -C /usr/local -xzf go1.23.0.linux-amd64.tar.gz \
    && rm go1.23.0.linux-amd64.tar.gz

ENV PATH=$PATH:/usr/local/go/bin
ENV GOTOOLCHAIN=local

# 2. Setup Build Directory
WORKDIR /go/src

# 3. Copy YOUR Fork and Proxy App
COPY ./quic-go-custom ./quic-go-custom
COPY ./proxy-app ./proxy-app

# 4. Build
WORKDIR /go/src/proxy-app
RUN go mod tidy
RUN go build -o /usr/local/bin/quic-proxy main.go


# ========================================
# Final Stage: Fetch Websites
# ========================================
FROM chromedriver as fetch-websites

# 1. Install Build Dependencies
# (Required for compiling Pandas/Numpy on Python 3.7)
RUN apt-get -qq update \
    && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y \
        wireshark-common \
        git \
        tcpdump \
        python3.7-dev \
        gcc \
        build-essential \
        pkg-config \
        libopenblas-dev \
        liblapack-dev \
        gfortran \
        libhdf5-dev \
    && rm -rf /var/lib/apt/lists/*

# 2. Upgrade Pip
RUN pip install --upgrade pip setuptools wheel

# 3. Install Numpy/Pandas specific versions for Python 3.7 compatibility
RUN pip install "Cython<3.0"
RUN pip install "numpy==1.19.0"
RUN pip install --no-build-isolation "pandas==1.0.5"

# 4. Install other requirements
COPY requirements.txt /tmp
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# 5. Install the Lab library
COPY lab.tar.gz /tmp
RUN pip install --pre /tmp/lab.tar.gz

# ---------------------------------------------------------
# COPY ARTIFACTS
# ---------------------------------------------------------
# Copy the compiled Go Proxy
COPY --from=go-builder /usr/local/bin/quic-proxy /usr/local/bin/quic-proxy

# Copy the Modified Python Script (The Logic with ProxiedChrome)
COPY fetch-websites /usr/local/bin/fetch-websites

# Copy the Wrapper Script (The VPN Setup)
COPY fetch-websites-wrapper /usr/local/bin/fetch-websites-wrapper

# Ensure scripts are executable
RUN chmod +x /usr/local/bin/fetch-websites /usr/local/bin/fetch-websites-wrapper

# =====================
# Entrypoint Configuration
# =====================
# We default to disabled Wireguard, but use the wrapper so it can be enabled via ENV.
ENV WIREGUARD=0
ENTRYPOINT ["fetch-websites-wrapper"]