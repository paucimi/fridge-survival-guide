#!/bin/bash
set -e
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
log()  { echo -e "${GREEN}✅ $1${NC}"; }
warn() { echo -e "${YELLOW}⚠️  $1${NC}"; }
err()  { echo -e "${RED}❌ $1${NC}"; exit 1; }

REGION="europe-west1"
REPO_NAME="fridge-repo"
SERVICE_NAME="fridge-app"
SA_NAME="fridge-cicd"
MODEL_LOCAL="models/yolov8_foodseg.pt"
PROJECT_ID=$(gcloud config get-value project 2>/dev/null)
GCS_BUCKET="fridge-models-${PROJECT_ID}"
[ -z "$PROJECT_ID" ] && err "Ejecuta: gcloud config set project TU_PROJECT_ID"

echo "═══════════════════════════════════════════════════"
echo "  🧊 Fridge Survival Guide — Setup GCP"
echo "  Proyecto : $PROJECT_ID  |  Región: $REGION"
echo "═══════════════════════════════════════════════════"

echo "📦 [1/7] Habilitando APIs..."
gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
    artifactregistry.googleapis.com storage.googleapis.com \
    aiplatform.googleapis.com --project="$PROJECT_ID" --quiet
log "APIs habilitadas"

echo "🗄️  [2/7] Artifact Registry..."
if ! gcloud artifacts repositories describe "$REPO_NAME" --location="$REGION" --project="$PROJECT_ID" &>/dev/null; then
    gcloud artifacts repositories create "$REPO_NAME" --repository-format=docker \
        --location="$REGION" --description="Fridge images" --project="$PROJECT_ID"
fi
gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet
log "Artifact Registry listo"

echo "🪣  [3/7] Cloud Storage..."
if ! gsutil ls "gs://${GCS_BUCKET}" &>/dev/null; then
    gsutil mb -p "$PROJECT_ID" -l "$REGION" "gs://${GCS_BUCKET}"
fi
log "Bucket listo: gs://${GCS_BUCKET}"

echo "⬆️  [4/7] Subiendo modelo..."
if [ -f "$MODEL_LOCAL" ]; then
    gsutil cp "$MODEL_LOCAL" "gs://${GCS_BUCKET}/yolov8_foodseg.pt"
    log "Modelo subido"
else
    warn "Modelo no encontrado, se usará fallback en Cloud Run"
fi

echo "🔑 [5/7] Service Account..."
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
if ! gcloud iam service-accounts describe "$SA_EMAIL" --project="$PROJECT_ID" &>/dev/null; then
    gcloud iam service-accounts create "$SA_NAME" --display-name="Fridge CI/CD" --project="$PROJECT_ID"
fi
for ROLE in roles/run.admin roles/storage.objectAdmin roles/artifactregistry.writer \
            roles/cloudbuild.builds.builder roles/iam.serviceAccountUser roles/aiplatform.user; do
    gcloud projects add-iam-policy-binding "$PROJECT_ID" \
        --member="serviceAccount:${SA_EMAIL}" --role="$ROLE" --condition=None --quiet 2>/dev/null || true
done
gcloud iam service-accounts keys create sa-key.json --iam-account="$SA_EMAIL" --project="$PROJECT_ID"
warn "AÑADE ESTOS SECRETS EN GITHUB (Settings → Secrets → Actions):"
warn "  GCP_PROJECT_ID  →  $PROJECT_ID"
warn "  GCP_CREDENTIALS →  (contenido del fichero sa-key.json)"
read -p "Presiona ENTER cuando hayas copiado los secrets..."

echo "📝 [6/7] Actualizando configs..."
sed -i "s/fridge-models-bucket/${GCS_BUCKET}/g" cloudbuild.yaml 2>/dev/null || true
echo "$GCS_BUCKET" > .gcs_bucket_name
log "Configs actualizadas"

echo "🚀 [7/7] Primer deploy (~15 min)..."
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/${SERVICE_NAME}:latest"
gcloud builds submit --tag "$IMAGE" --project="$PROJECT_ID" --timeout=1200s
gcloud run deploy "$SERVICE_NAME" --image="$IMAGE" --region="$REGION" \
    --platform=managed --allow-unauthenticated --memory=4Gi --cpu=2 \
    --min-instances=0 --max-instances=3 --timeout=300 --port=8501 \
    --set-env-vars="GCS_BUCKET=${GCS_BUCKET},GOOGLE_CLOUD_PROJECT=${PROJECT_ID},VERTEX_AI_LOCATION=${REGION}" \
    --project="$PROJECT_ID"

APP_URL=$(gcloud run services describe "$SERVICE_NAME" --region="$REGION" --format='value(status.url)' --project="$PROJECT_ID")
echo ""
log "🎉 ¡Deploy completado! App en: $APP_URL"
warn "Borra la clave: rm sa-key.json"
