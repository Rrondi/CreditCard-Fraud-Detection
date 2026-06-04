# Deploy fraud detection web app on AWS

HTML UI (Flask) — upload CSV, adjust threshold, view flagged transactions, download results.

## Before you deploy

1. Train models locally:

   ```powershell
   python main.py
   ```

2. Confirm `outputs/` contains:
   - `supervised_model.joblib`
   - `anomaly_model.joblib`
   - `scaler.joblib`

3. Test locally:

   ```powershell
   pip install flask gunicorn
   python run_web.py
   ```

   Open http://localhost:8000

---

## Option A — AWS Elastic Beanstalk (easiest, no Docker)

Good for beginners. Python platform runs `Procfile` + gunicorn.

### 1. Create deployment zip

From project root, zip **without** the huge CSV or `.venv`:

```
CreditCardFraudDetection.zip
├── src/
├── web/
├── outputs/          ← required
├── wsgi.py
├── Procfile
├── requirements.txt
├── config.yaml
```

PowerShell example:

```powershell
cd CreditCardFraudDetection
Compress-Archive -Path src, web, outputs, wsgi.py, Procfile, requirements.txt, config.yaml -DestinationPath deploy.zip -Force
```

### 2. Elastic Beanstalk console

1. AWS Console → **Elastic Beanstalk** → **Create application**
2. Platform: **Python 3.11** running on **64bit Amazon Linux 2023**
3. Upload `deploy.zip`
4. After deploy, open the environment URL

### 3. Environment variables (Configuration → Software)

| Name | Value |
|------|--------|
| `SECRET_KEY` | long random string |
| `MODELS_DIR` | `outputs` |
| `DEFAULT_THRESHOLD` | `0.35` |

### 4. Health check

Set path to `/health` in load balancer health check (optional).

---

## Option B — AWS App Runner (Docker, simple)

1. Push image to **Amazon ECR** (or connect GitHub to App Runner).

2. Build locally (includes models in image):

   ```powershell
   docker build -t fraud-detection .
   ```

3. App Runner → Create service → container image → port **8000**.

4. Environment variables: same as above.

---

## Option C — EC2 (full control)

1. Launch **Amazon Linux 2023** or Ubuntu EC2 (t3.small+).
2. Install Python 3.11, clone/copy project + `outputs/`.
3. Run:

   ```bash
   pip install -r requirements.txt
   gunicorn wsgi:application --bind 0.0.0.0:8000
   ```

4. Security group: allow inbound **80** or **8000**.
5. Optional: nginx reverse proxy + HTTPS with ACM certificate.

---

## Option D — ECS Fargate

Use the provided `Dockerfile`. Push to ECR, create ECS task on port 8000, ALB in front.

---

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODELS_DIR` | `outputs` | Folder with `.joblib` models |
| `SECRET_KEY` | (dev) | Flask session secret — **set in production** |
| `DEFAULT_THRESHOLD` | `0.35` | Initial slider value |
| `MAX_UPLOAD_MB` | `50` | Max CSV upload size |

---

## What users see

1. Home page — upload CSV + threshold slider
2. Results — metrics, flagged table
3. Download — full scored CSV

---

## Cost tips (Free tier / low cost)

- **Elastic Beanstalk** t3.micro (free tier eligible 12 months)
- Stop environment when not demoing
- Do **not** bundle `creditcard.csv` in the zip — users upload their own batches

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| 502 Bad Gateway | Increase gunicorn `--timeout 120`; models load slowly on first request |
| Models missing | Include `outputs/` in zip or Docker image |
| Upload too large | Raise `MAX_UPLOAD_MB` or use smaller CSV batches |
| Module not found | Zip must include `src/` and `web/` at root level |
