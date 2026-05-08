# GipSTT Production Deployment Guide

Complete guide for deploying GipSTT server in production environments.

## Table of Contents

1. [Pre-Deployment Checklist](#pre-deployment-checklist)
2. [System Requirements](#system-requirements)
3. [Installation](#installation)
4. [Configuration](#configuration)
5. [Systemd Service Setup](#systemd-service-setup)
6. [Firewall Configuration](#firewall-configuration)
7. [Reverse Proxy Setup](#reverse-proxy-setup)
8. [Monitoring](#monitoring)
9. [Performance Tuning](#performance-tuning)
10. [Security Hardening](#security-hardening)
11. [Backup and Recovery](#backup-and-recovery)
12. [Troubleshooting](#troubleshooting)

---

## Pre-Deployment Checklist

Before deploying to production, ensure:

- [ ] Server meets minimum system requirements
- [ ] Network connectivity between Asterisk PBX and GipSTT server
- [ ] Firewall rules configured for RTP and HTTP traffic
- [ ] Webhook endpoint is accessible and tested
- [ ] Signing secret configured for webhook security
- [ ] Logging directory has sufficient disk space
- [ ] Model cache directory has sufficient disk space (~500MB)
- [ ] Monitoring and alerting configured
- [ ] Backup strategy in place

---

## System Requirements

### Minimum Requirements

- **CPU**: 4 cores (2.0 GHz+)
- **RAM**: 4 GB
- **Disk**: 10 GB free space
- **OS**: Linux (Ubuntu 20.04+, CentOS 8+, Debian 11+)
- **Python**: 3.11 or higher
- **Network**: 1 Gbps NIC

### Recommended Requirements

- **CPU**: 8 cores (2.5 GHz+)
- **RAM**: 8 GB
- **Disk**: 50 GB free space (SSD preferred)
- **OS**: Ubuntu 22.04 LTS
- **Python**: 3.11
- **Network**: 1 Gbps NIC with low latency to Asterisk PBX

### Capacity Planning

- **Per session**: ~250 MB RAM, ~25% of 1 CPU core
- **10 concurrent sessions**: 4 GB RAM, 4 CPU cores
- **20 concurrent sessions**: 8 GB RAM, 8 CPU cores

---

## Installation

### 1. Create Service User

```bash
sudo useradd -r -s /bin/bash -d /opt/gipstt -m gipstt
sudo su - gipstt
```

### 2. Install System Dependencies

**Ubuntu/Debian**:
```bash
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3.11-dev \
  build-essential git curl
```

**CentOS/RHEL**:
```bash
sudo yum install -y python311 python311-devel gcc gcc-c++ git curl
```

### 3. Clone Repository

```bash
cd /opt/gipstt
git clone <repository-url> app
cd app
```

### 4. Create Virtual Environment

```bash
python3.11 -m venv venv
source venv/bin/activate
```

### 5. Install Python Dependencies

```bash
pip install --upgrade pip
pip install -e .
```

### 6. Create Required Directories

```bash
mkdir -p /opt/gipstt/app/logs
mkdir -p /opt/gipstt/app/models
```

---

## Configuration

### 1. Create Production Config

```bash
cp config.yaml config.prod.yaml
```

### 2. Edit Production Config

```yaml
http:
  host: "127.0.0.1"  # Bind to localhost if using reverse proxy
  port: 8090

rtp:
  port_range: [40000, 41000]  # Adjust based on max concurrent calls
  max_sessions: 20             # Adjust based on CPU capacity

vad:
  silence_threshold_ms: 500
  speech_prob_threshold: 0.5
  min_segment_ms: 200

inference:
  thread_pool_size: 8          # Match or exceed max_sessions
  max_buffer_seconds: 30
  min_confidence: 0.6

callback:
  timeout_seconds: 5           # Increase for slow webhooks
  retries: 2                   # More retries for production
  signing_secret: "your-secret-key-here"  # REQUIRED for production

model:
  hf_repo: "g-group-ai-lab/gipformer-65M-rnnt"
  cache_dir: "/opt/gipstt/app/models"
  num_threads: 1

logging:
  level: "INFO"                # Use "WARNING" for less verbose logs
  file: "/opt/gipstt/app/logs/stt.log"
  rotation:
    max_bytes: 52428800        # 50MB
    backup_count: 10
  format: "json"               # JSON for log aggregation
```

### 3. Set Permissions

```bash
chmod 600 config.prod.yaml  # Protect secrets
chown gipstt:gipstt config.prod.yaml
```

---

## Systemd Service Setup

### 1. Create Service File

```bash
sudo nano /etc/systemd/system/gipstt.service
```

```ini
[Unit]
Description=GipSTT Real-time Vietnamese Speech-to-Text Server
After=network.target
Wants=network-online.target

[Service]
Type=simple
User=gipstt
Group=gipstt
WorkingDirectory=/opt/gipstt/app
Environment="PATH=/opt/gipstt/app/venv/bin"
ExecStart=/opt/gipstt/app/venv/bin/python -m gipstt.main
Restart=always
RestartSec=10
StandardOutput=journal
StandardError=journal
SyslogIdentifier=gipstt

# Security hardening
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths=/opt/gipstt/app/logs /opt/gipstt/app/models

# Resource limits
LimitNOFILE=65536
LimitNPROC=4096

[Install]
WantedBy=multi-user.target
```

### 2. Enable and Start Service

```bash
sudo systemctl daemon-reload
sudo systemctl enable gipstt
sudo systemctl start gipstt
```

### 3. Check Service Status

```bash
sudo systemctl status gipstt
sudo journalctl -u gipstt -f  # Follow logs
```

### 4. Service Management Commands

```bash
# Start service
sudo systemctl start gipstt

# Stop service
sudo systemctl stop gipstt

# Restart service
sudo systemctl restart gipstt

# View logs
sudo journalctl -u gipstt -n 100  # Last 100 lines
sudo journalctl -u gipstt --since "1 hour ago"
```

---

## Firewall Configuration

### UFW (Ubuntu)

```bash
# Allow HTTP API (if not using reverse proxy)
sudo ufw allow 8090/tcp

# Allow RTP port range
sudo ufw allow 40000:41000/udp

# Enable firewall
sudo ufw enable
```

### Firewalld (CentOS/RHEL)

```bash
# Allow HTTP API
sudo firewall-cmd --permanent --add-port=8090/tcp

# Allow RTP port range
sudo firewall-cmd --permanent --add-port=40000-41000/udp

# Reload firewall
sudo firewall-cmd --reload
```

### iptables

```bash
# Allow HTTP API
sudo iptables -A INPUT -p tcp --dport 8090 -j ACCEPT

# Allow RTP port range
sudo iptables -A INPUT -p udp --dport 40000:41000 -j ACCEPT

# Save rules
sudo iptables-save > /etc/iptables/rules.v4
```

---

## Reverse Proxy Setup

### Nginx

**Install Nginx**:
```bash
sudo apt install nginx
```

**Create config**:
```bash
sudo nano /etc/nginx/sites-available/gipstt
```

```nginx
upstream gipstt {
    server 127.0.0.1:8090;
    keepalive 32;
}

server {
    listen 80;
    server_name stt.example.com;

    # Redirect to HTTPS
    return 301 https://$server_name$request_uri;
}

server {
    listen 443 ssl http2;
    server_name stt.example.com;

    # SSL certificates (use Let's Encrypt)
    ssl_certificate /etc/letsencrypt/live/stt.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/stt.example.com/privkey.pem;
    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_ciphers HIGH:!aNULL:!MD5;

    # Logging
    access_log /var/log/nginx/gipstt-access.log;
    error_log /var/log/nginx/gipstt-error.log;

    # Proxy settings
    location / {
        proxy_pass http://gipstt;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header Connection "";
        
        # Timeouts
        proxy_connect_timeout 60s;
        proxy_send_timeout 60s;
        proxy_read_timeout 60s;
    }

    # Health check endpoint (no auth required)
    location /health {
        proxy_pass http://gipstt;
        access_log off;
    }
}
```

**Enable site**:
```bash
sudo ln -s /etc/nginx/sites-available/gipstt /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl reload nginx
```

### Apache

```bash
sudo apt install apache2
sudo a2enmod proxy proxy_http ssl
```

```apache
<VirtualHost *:443>
    ServerName stt.example.com
    
    SSLEngine on
    SSLCertificateFile /etc/letsencrypt/live/stt.example.com/fullchain.pem
    SSLCertificateKeyFile /etc/letsencrypt/live/stt.example.com/privkey.pem
    
    ProxyPreserveHost On
    ProxyPass / http://127.0.0.1:8090/
    ProxyPassReverse / http://127.0.0.1:8090/
    
    ErrorLog ${APACHE_LOG_DIR}/gipstt-error.log
    CustomLog ${APACHE_LOG_DIR}/gipstt-access.log combined
</VirtualHost>
```

---

## Monitoring

### Health Check Monitoring

**Nagios/Icinga check**:
```bash
#!/bin/bash
# check_gipstt.sh

response=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:8090/health)

if [ "$response" -eq 200 ]; then
    echo "OK - GipSTT is healthy"
    exit 0
else
    echo "CRITICAL - GipSTT health check failed (HTTP $response)"
    exit 2
fi
```

### Prometheus Metrics

Create a metrics exporter script:

```python
# metrics_exporter.py
import requests
import time
from prometheus_client import start_http_server, Gauge

# Define metrics
active_sessions = Gauge('gipstt_active_sessions', 'Number of active sessions')
ports_available = Gauge('gipstt_ports_available', 'Number of available ports')
model_loaded = Gauge('gipstt_model_loaded', 'Whether model is loaded')

def collect_metrics():
    try:
        response = requests.get('http://localhost:8090/health', timeout=5)
        data = response.json()
        
        active_sessions.set(data['active_sessions'])
        ports_available.set(data['ports_available'])
        model_loaded.set(1 if data['model_loaded'] else 0)
    except Exception as e:
        print(f"Error collecting metrics: {e}")

if __name__ == '__main__':
    start_http_server(9090)  # Expose metrics on port 9090
    while True:
        collect_metrics()
        time.sleep(15)
```

### Log Monitoring

**Logrotate config**:
```bash
sudo nano /etc/logrotate.d/gipstt
```

```
/opt/gipstt/app/logs/*.log {
    daily
    rotate 30
    compress
    delaycompress
    notifempty
    missingok
    copytruncate
}
```

**ELK Stack integration** (if using JSON logging):
```bash
# Filebeat config
filebeat.inputs:
- type: log
  enabled: true
  paths:
    - /opt/gipstt/app/logs/stt.log
  json.keys_under_root: true
  json.add_error_key: true

output.elasticsearch:
  hosts: ["localhost:9200"]
```

---

## Performance Tuning

### System Tuning

**Increase file descriptors**:
```bash
# /etc/security/limits.conf
gipstt soft nofile 65536
gipstt hard nofile 65536
```

**Network tuning**:
```bash
# /etc/sysctl.conf
net.core.rmem_max = 134217728
net.core.wmem_max = 134217728
net.ipv4.udp_mem = 102400 873800 16777216
net.core.netdev_max_backlog = 5000
```

Apply:
```bash
sudo sysctl -p
```

### Application Tuning

**Optimize thread pool**:
- Set `inference.thread_pool_size` to number of CPU cores
- Ensure `thread_pool_size >= max_sessions`

**Optimize VAD**:
- Lower `vad.silence_threshold_ms` for faster response (but more segments)
- Increase `vad.min_segment_ms` to filter out very short utterances

**Optimize callbacks**:
- Increase `callback.timeout_seconds` if webhook is slow
- Reduce `callback.retries` if webhook is fast and reliable

### Load Testing

```bash
# Install locust
pip install locust

# Create load test script (locustfile.py)
from locust import HttpUser, task, between

class GipSTTUser(HttpUser):
    wait_time = between(1, 3)
    
    @task
    def start_session(self):
        self.client.post("/session/start", json={
            "call_id": f"load-test-{self.environment.runner.user_count}",
            "speaker": "caller",
            "callback_url": "http://example.com/webhook",
            "sample_rate": 16000
        })

# Run load test
locust -f locustfile.py --host http://localhost:8090
```

---

## Security Hardening

### 1. Enable Webhook Signing

Always set `callback.signing_secret` in production:

```yaml
callback:
  signing_secret: "$(openssl rand -hex 32)"
```

### 2. Network Isolation

- Run GipSTT in a private network
- Only expose necessary ports
- Use VPN for administrative access

### 3. Reverse Proxy Authentication

Add basic auth to Nginx:

```nginx
location / {
    auth_basic "Restricted";
    auth_basic_user_file /etc/nginx/.htpasswd;
    proxy_pass http://gipstt;
}
```

Create password file:
```bash
sudo htpasswd -c /etc/nginx/.htpasswd admin
```

### 4. Rate Limiting

Add rate limiting to Nginx:

```nginx
limit_req_zone $binary_remote_addr zone=gipstt:10m rate=10r/s;

location /session/start {
    limit_req zone=gipstt burst=20;
    proxy_pass http://gipstt;
}
```

### 5. Fail2Ban

Protect against brute force:

```bash
# /etc/fail2ban/filter.d/gipstt.conf
[Definition]
failregex = ^.*"POST /session/start.*" 401
ignoreregex =

# /etc/fail2ban/jail.local
[gipstt]
enabled = true
port = http,https
filter = gipstt
logpath = /var/log/nginx/gipstt-access.log
maxretry = 5
bantime = 3600
```

---

## Backup and Recovery

### Configuration Backup

```bash
#!/bin/bash
# backup_config.sh

BACKUP_DIR="/opt/gipstt/backups"
DATE=$(date +%Y%m%d_%H%M%S)

mkdir -p $BACKUP_DIR
tar -czf $BACKUP_DIR/config_$DATE.tar.gz \
  /opt/gipstt/app/config.prod.yaml \
  /etc/systemd/system/gipstt.service

# Keep only last 30 days
find $BACKUP_DIR -name "config_*.tar.gz" -mtime +30 -delete
```

### Log Backup

Logs are automatically rotated by the application. For long-term storage:

```bash
# Sync to S3 (example)
aws s3 sync /opt/gipstt/app/logs/ s3://my-bucket/gipstt-logs/ \
  --exclude "*" --include "*.log.gz"
```

### Disaster Recovery

**Recovery steps**:

1. Install GipSTT on new server (follow Installation section)
2. Restore configuration:
   ```bash
   tar -xzf config_backup.tar.gz -C /
   ```
3. Start service:
   ```bash
   sudo systemctl start gipstt
   ```
4. Verify health:
   ```bash
   curl http://localhost:8090/health
   ```

---

## Troubleshooting

### Service Won't Start

**Check logs**:
```bash
sudo journalctl -u gipstt -n 50
```

**Common issues**:
- Port already in use: `sudo lsof -i :8090`
- Permission denied: Check file ownership and permissions
- Missing dependencies: Reinstall with `pip install -e .`
- Config file errors: Validate YAML syntax

### High CPU Usage

**Diagnose**:
```bash
top -u gipstt
ps aux | grep gipstt
```

**Solutions**:
- Reduce `inference.thread_pool_size`
- Limit `rtp.max_sessions`
- Check for audio loops (same audio sent repeatedly)

### Memory Leaks

**Monitor memory**:
```bash
watch -n 5 'ps aux | grep gipstt | grep -v grep'
```

**Solutions**:
- Ensure sessions are stopped properly
- Check for orphaned sessions: `curl http://localhost:8090/sessions`
- Reduce `inference.max_buffer_seconds`
- Restart service periodically (add to cron)

### Network Issues

**Test RTP connectivity**:
```bash
# Send test UDP packet
echo "test" | nc -u localhost 40001
```

**Check firewall**:
```bash
sudo iptables -L -n -v | grep 40000
```

**Verify port allocation**:
```bash
sudo netstat -ulnp | grep python
```

### Webhook Failures

**Test webhook manually**:
```bash
curl -X POST http://your-webhook-url/webhook \
  -H "Content-Type: application/json" \
  -d '{"call_id":"test","speaker":"caller","text":"test","start_ms":0,"end_ms":1000,"confidence":0.9}'
```

**Check logs**:
```bash
grep "callback" /opt/gipstt/app/logs/stt.log | tail -20
```

---

## Maintenance

### Regular Tasks

**Daily**:
- Check service status: `systemctl status gipstt`
- Monitor disk space: `df -h /opt/gipstt`
- Review error logs: `journalctl -u gipstt --since today | grep ERROR`

**Weekly**:
- Review active sessions: `curl http://localhost:8090/sessions`
- Check resource usage: `top -u gipstt`
- Backup configuration

**Monthly**:
- Update dependencies: `pip install --upgrade -e .`
- Review and archive old logs
- Performance review and tuning

### Updates

```bash
# Stop service
sudo systemctl stop gipstt

# Backup current version
cd /opt/gipstt/app
git tag backup-$(date +%Y%m%d)

# Pull updates
git pull origin main

# Update dependencies
source venv/bin/activate
pip install --upgrade -e .

# Start service
sudo systemctl start gipstt

# Verify
curl http://localhost:8090/health
```

---

## Support

For production issues:
- Check logs: `/opt/gipstt/app/logs/stt.log`
- Review systemd logs: `journalctl -u gipstt`
- See [API.md](API.md) for API troubleshooting
- See [README.md](../README.md) for general troubleshooting
