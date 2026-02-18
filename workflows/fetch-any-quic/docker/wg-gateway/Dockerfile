# Configure a Wireguard VPN Server for the experiment
#
# Each VPN server hosts services multiple clients.  The approach used 
# was taken from [1].
#
# References
# ----------
# [1] https://medium.com/@firizki/running-wireguard-on-docker-container-76355c43787c
#
# TODO: Determine whether this requires wireguard to be installed on the host 

FROM python:3.7-slim-buster

#
# Install Wireguard (from backports) and any necessary dependencies
#
RUN sed -i 's/deb.debian.org/archive.debian.org/g' /etc/apt/sources.list \
    && sed -i 's|security.debian.org/debian-security|archive.debian.org/debian-security|g' /etc/apt/sources.list \
    && sed -i '/buster-updates/d' /etc/apt/sources.list \
    && echo "deb http://archive.debian.org/debian buster-backports main" \
        > /etc/apt/sources.list.d/backports.list \
    && apt-get -qq update \
    && apt-mark hold nftables \
    && apt-get -qq install -y iptables iproute2 wireguard procps \
    && rm -rf /var/lib/apt/lists/*

COPY run-vpn-server /usr/local/sbin/run-vpn-server

CMD ["run-vpn-server"]
