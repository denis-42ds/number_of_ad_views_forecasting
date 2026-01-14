# 🚀 Deployment Instructions

Complete guide for deploying the Telegram Ad Predictor API.

## 📋 Pre-Deployment Checklist

- [ ] Model trained and saved in `models/`
- [ ] Statistics exported to `assets/`
- [ ] Tests passing (`pytest services/tests/test_api.py`)
- [ ] Docker installed (version 20.10+)
- [ ] Sufficient resources (2+ CPU cores, 4+ GB RAM)

## 🔧 Step-by-Step Deployment

### Step 1: Prepare Files

```bash
# 1. Train model (if not done yet)
python src/temporal_aware_pipeline.py

# 2. Export statistics
python src/save_global_stats.py

# 3. Verify files exist
ls models/temporal_aware_*.cbm
ls assets/global_stats.pkl
ls assets/global_stats.json

# 4. Copy latest model to a known name (for Docker)
cp models/temporal_aware_$(ls -t models/ | head -1) models/latest_model.cbm
```

### Step 2: Optimize Docker Image

#### Create `.dockerignore`

Create `services/.dockerignore`:

```text
# Data files (not needed in container)
data/*.csv
submissions/*.csv

# Development files
notebooks/
*.ipynb
__pycache__/
*.pyc
*.pyo
*.pyd
.pytest_cache/
.coverage
htmlcov/

# Git
.git/
.gitignore

# Documentation
README.md
LICENSE
docs/

# IDE
.vscode/
.idea/
*.swp
*.swo

# Environment
.env
venv/
*.egg-info/

# Large asset files (unless needed)
assets/*.png
assets/*.jpg
```

#### Minimal Dockerfile (Production)

Create `services/Dockerfile.minimal`:

```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install only runtime dependencies
COPY services/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only necessary files
COPY services/app ./services/app
COPY models/latest_model.cbm ./models/latest_model.cbm
COPY assets/global_stats.pkl ./assets/

# Environment
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Non-root user
RUN useradd -m apiuser && chown -R apiuser:apiuser /app
USER apiuser

EXPOSE 8000

CMD ["uvicorn", "services.app.ad_app:app", \
     "--host", "0.0.0.0", \
     "--port", "8000"]
```

### Step 3: Build Docker Image

```bash
# Standard build
docker build -t telegram-ad-predictor:v2.0 -f services/Dockerfile .

# Check image size
docker images telegram-ad-predictor:v2.0

# Expected size: ~1.5-2 GB (depending on model size)
```

### Step 4: Test Locally

```bash
# Run container
docker run -d -p 8000:8000 --name test-api telegram-ad-predictor:v2.0

# Wait for startup (check logs)
docker logs -f test-api

# Test health endpoint
curl http://localhost:8000/health

# Test prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"cpm": 100, "channel": "test", "date": "2025-06-01"}'

# If OK, stop and remove test container
docker stop test-api && docker rm test-api
```

### Step 5: Production Deployment

#### Option A: Docker Compose (Recommended)

Create `docker-compose.prod.yml`:

```yaml
version: '3.8'

services:
  api:
    image: telegram-ad-predictor:v2.0
    container_name: telegram-ad-api
    ports:
      - "8000:8000"
    environment:
      - LOG_LEVEL=info
    deploy:
      resources:
        limits:
          cpus: '2'
          memory: 2G
        reservations:
          cpus: '1'
          memory: 1G
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 40s
    logging:
      driver: "json-file"
      options:
        max-size: "10m"
        max-file: "3"
```

Deploy:

```bash
docker-compose -f docker-compose.prod.yml up -d

# Check status
docker-compose -f docker-compose.prod.yml ps

# View logs
docker-compose -f docker-compose.prod.yml logs -f
```

#### Option B: Direct Docker Run

```bash
docker run -d \
  --name telegram-ad-api \
  -p 8000:8000 \
  --memory=2g \
  --cpus=2 \
  --restart=unless-stopped \
  --health-cmd="curl -f http://localhost:8000/health || exit 1" \
  --health-interval=30s \
  --health-timeout=10s \
  --health-retries=3 \
  telegram-ad-predictor:v2.0
```

#### Option C: Systemd Service (Linux)

Create `/etc/systemd/system/telegram-ad-api.service`:

```ini
[Unit]
Description=Telegram Ad Predictor API
After=network.target
Wants=network-online.target

[Service]
Type=simple
User=apiuser
Group=apiuser
WorkingDirectory=/opt/telegram-ad-predictor
ExecStart=/opt/telegram-ad-predictor/venv/bin/uvicorn services.app.ad_app:app --host 0.0.0.0 --port 8000 --workers 2
Restart=always
RestartSec=10

# Resource limits
MemoryLimit=2G
CPUQuota=200%

# Logging
StandardOutput=journal
StandardError=journal
SyslogIdentifier=telegram-ad-api

[Install]
WantedBy=multi-user.target
```

Deploy:

```bash
# Enable and start service
sudo systemctl daemon-reload
sudo systemctl enable telegram-ad-api
sudo systemctl start telegram-ad-api

# Check status
sudo systemctl status telegram-ad-api

# View logs
sudo journalctl -u telegram-ad-api -f
```

### Step 6: Setup Nginx Reverse Proxy (Optional)

```nginx
# /etc/nginx/sites-available/telegram-ad-api

upstream telegram_api {
    server 127.0.0.1:8000;
}

server {
    listen 80;
    server_name api.yourdomain.com;

    location / {
        proxy_pass http://telegram_api;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # Timeouts
        proxy_connect_timeout 60s;
        proxy_send_timeout 60s;
        proxy_read_timeout 60s;
    }

    # Health check endpoint
    location /health {
        proxy_pass http://telegram_api/health;
        access_log off;
    }
}
```

Enable:

```bash
sudo ln -s /etc/nginx/sites-available/telegram-ad-api /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl reload nginx
```

### Step 7: Monitoring Setup

#### Prometheus Metrics (Optional)

Add to `services/requirements.txt`:
```
prometheus-fastapi-instrumentator==6.1.0
```

Update `ad_app.py`:
```python
from prometheus_fastapi_instrumentator import Instrumentator

# After app = FastAPI(...)
Instrumentator().instrument(app).expose(app)
```

#### Health Check Script

Create `scripts/healthcheck.sh`:

```bash
#!/bin/bash

HEALTH_URL="http://localhost:8000/health"
MAX_RETRIES=3
RETRY_DELAY=5

for i in $(seq 1 $MAX_RETRIES); do
    HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" $HEALTH_URL)
    
    if [ "$HTTP_CODE" -eq 200 ]; then
        echo "✅ API is healthy"
        exit 0
    else
        echo "⚠️  Health check failed (attempt $i/$MAX_RETRIES), HTTP code: $HTTP_CODE"
        sleep $RETRY_DELAY
    fi
done

echo "❌ API is unhealthy after $MAX_RETRIES attempts"
exit 1
```

Make executable:
```bash
chmod +x scripts/healthcheck.sh
```

Add to crontab:
```bash
# Check every 5 minutes
*/5 * * * * /path/to/scripts/healthcheck.sh >> /var/log/api-healthcheck.log 2>&1
```

## 🔒 Security Recommendations

1. **API Key Authentication** (if needed):
   ```python
   from fastapi import Security, HTTPException
   from fastapi.security import APIKeyHeader
   
   API_KEY_HEADER = APIKeyHeader(name="X-API-Key")
   
   async def verify_api_key(api_key: str = Security(API_KEY_HEADER)):
       if api_key != os.getenv("API_KEY"):
           raise HTTPException(status_code=403)
   ```

2. **Rate Limiting**:
   ```bash
   pip install slowapi
   ```

3. **HTTPS** (use Let's Encrypt):
   ```bash
   sudo certbot --nginx -d api.yourdomain.com
   ```

4. **Firewall**:
   ```bash
   sudo ufw allow 80/tcp
   sudo ufw allow 443/tcp
   sudo ufw enable
   ```

## 📊 Performance Tuning

### For High Load

```bash
# Increase workers (rule of thumb: 2 * CPU cores + 1)
docker run -d \
  -p 8000:8000 \
  -e WORKERS=5 \
  telegram-ad-predictor:v2.0

# Or modify CMD in Dockerfile:
CMD ["uvicorn", "services.app.ad_app:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "4"]
```

### Memory Optimization

If facing OOM issues:

```dockerfile
# Add to Dockerfile
ENV PYTHONMALLOC=malloc
ENV MALLOC_TRIM_THRESHOLD_=100000
```

## 🧪 Production Testing

```bash
# Load testing with Apache Bench
ab -n 1000 -c 10 -p request.json -T application/json \
   http://localhost:8000/predict

# Or with hey
hey -n 1000 -c 10 -m POST \
    -H "Content-Type: application/json" \
    -d '{"cpm":100,"channel":"test","date":"2025-06-01"}' \
    http://localhost:8000/predict
```

## 🔄 Updates and Rollback

### Update Deployment

```bash
# 1. Build new version
docker build -t telegram-ad-predictor:v2.1 -f services/Dockerfile .

# 2. Stop old container
docker stop telegram-ad-api

# 3. Remove old container
docker rm telegram-ad-api

# 4. Start new version
docker run -d --name telegram-ad-api ... telegram-ad-predictor:v2.1
```

### Rollback

```bash
# If new version fails
docker stop telegram-ad-api
docker rm telegram-ad-api

# Restart previous version
docker run -d --name telegram-ad-api ... telegram-ad-predictor:v2.0
```

## 📝 Maintenance

### Log Rotation

```bash
# If using Docker default json-file logging
docker run -d \
  --log-opt max-size=10m \
  --log-opt max-file=3 \
  telegram-ad-predictor:v2.0
```

### Backup

```bash
# Backup model and stats
tar -czf backup-$(date +%Y%m%d).tar.gz models/ assets/

# Backup to remote
rsync -avz backup-*.tar.gz user@backup-server:/backups/
```

## ✅ Deployment Verification

After deployment, verify:

1. **Health endpoint**: `curl http://your-domain/health`
2. **Predict endpoint**: Test with sample data
3. **API docs**: Visit `http://your-domain/docs`
4. **Resource usage**: `docker stats telegram-ad-api`
5. **Logs**: `docker logs telegram-ad-api`

## 🆘 Troubleshooting

### Container won't start

```bash
# Check logs
docker logs telegram-ad-api

# Common issues:
# - Model file not found → copy model to correct location
# - Stats not loaded → run save_global_stats.py
# - Port already in use → change port mapping
```

### High memory usage

```bash
# Check memory
docker stats telegram-ad-api

# Solutions:
# - Reduce workers
# - Increase container memory limit
# - Optimize model loading
```

### Slow predictions

```bash
# Profile prediction time
time curl -X POST http://localhost:8000/predict ...

# Solutions:
# - Check model size
# - Enable model caching
# - Use more workers
```

## 📚 Additional Resources

- [FastAPI Deployment](https://fastapi.tiangolo.com/deployment/)
- [Docker Best Practices](https://docs.docker.com/develop/dev-best-practices/)
- [Uvicorn Settings](https://www.uvicorn.org/settings/)
- [Nginx Reverse Proxy](https://docs.nginx.com/nginx/admin-guide/web-server/reverse-proxy/)