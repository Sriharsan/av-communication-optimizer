# Deployment Guide

## Prerequisites
1. Google Cloud Account with \ free credits
2. Python 3.11+
3. gcloud CLI installed

## Local Testing

\\\powershell
# Install dependencies
pip install -r requirements.txt

# Run locally
streamlit run app/main.py
\\\

## Google Cloud Deployment

### Step 1: Setup GCP Project
\\\powershell
# Login
gcloud auth login

# Create project
gcloud projects create av-optimizer-PROJECT_ID

# Set project
gcloud config set project av-optimizer-PROJECT_ID

# Enable APIs
gcloud services enable run.googleapis.com
gcloud services enable cloudbuild.googleapis.com
gcloud services enable firestore.googleapis.com
gcloud services enable monitoring.googleapis.com
\\\

### Step 2: Deploy to Cloud Run
\\\powershell
# Submit build
gcloud builds submit --config cloudbuild.yaml

# Or manual deploy
gcloud run deploy av-optimizer \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2
\\\

### Step 3: Access Application
\\\
Service URL: https://av-optimizer-XXXXX-uc.a.run.app
\\\

## Monitoring
- Cloud Console: https://console.cloud.google.com
- Logs: Cloud Logging
- Metrics: Cloud Monitoring

## Cost Estimate
- Free tier: \ credits
- Cloud Run: ~\.10/day for dev
- Storage: ~\.01/GB/month
- Total: <\/month for testing
