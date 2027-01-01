#!/usr/bin/env bash
set -euo pipefail

IMAGE_URI="${1:?Usage: deploy-server.sh <image-uri>}"
source /etc/metamorph/stack.env

exec 9>/var/lock/metamorph-deploy.lock
flock 9

mkdir -p /etc/nginx/snippets

cat <<'EOF' > /etc/nginx/nginx.conf
user nginx;
worker_processes auto;
error_log /var/log/nginx/error.log notice;
pid /run/nginx.pid;

include /usr/share/nginx/modules/*.conf;

events {
    worker_connections 1024;
}

http {
    log_format  main  '$remote_addr - $remote_user [$time_local] "$request" '
                      '$status $body_bytes_sent "$http_referer" '
                      '"$http_user_agent" "$http_x_forwarded_for"';

    access_log  /var/log/nginx/access.log  main;

    server_tokens       off;
    sendfile            on;
    tcp_nopush          on;
    keepalive_timeout   65;
    types_hash_max_size 4096;

    include             /etc/nginx/mime.types;
    default_type        application/octet-stream;

    map $http_upgrade $connection_upgrade {
        default upgrade;
        ''      '';
    }

    map $http_cloudfront_forwarded_proto $forwarded_proto {
        default $http_cloudfront_forwarded_proto;
        ''      $scheme;
    }

    map $http_cloudfront_viewer_address $client_real_ip {
        ~^\[?([^\]]+?)\]?:[0-9]+$ $1;
        default $remote_addr;
    }

    include /etc/nginx/conf.d/*.conf;
}
EOF

ORIGIN_VERIFY_SNIPPET="/etc/nginx/snippets/metamorph-origin-verify.conf"
if [ -n "${ORIGIN_VERIFY_SECRET_ARN:-}" ]; then
  ORIGIN_VERIFY_SECRET_VAL="$(aws secretsmanager get-secret-value --region "$AWS_REGION" --secret-id "$ORIGIN_VERIFY_SECRET_ARN" --query SecretString --output text)"
  umask 077
  cat <<ORIGIN_EOF > "${ORIGIN_VERIFY_SNIPPET}.tmp"
if (\$http_x_origin_verify != "${ORIGIN_VERIFY_SECRET_VAL}") {
    return 403;
}
ORIGIN_EOF
  chmod 600 "${ORIGIN_VERIFY_SNIPPET}.tmp"
  mv "${ORIGIN_VERIFY_SNIPPET}.tmp" "$ORIGIN_VERIFY_SNIPPET"
else
  : > "$ORIGIN_VERIFY_SNIPPET"
fi

cat <<'EOF' > /etc/nginx/snippets/metamorph-proxy.conf
client_max_body_size 50M;

location / {
    include /etc/nginx/snippets/metamorph-origin-verify.conf;
    proxy_pass http://metamorph_api;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection $connection_upgrade;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $client_real_ip;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $forwarded_proto;
    # Strip shared origin secret and untrusted third-party geo headers; only CloudFront's
    # CloudFront-Viewer-Country is authoritative on this origin.
    proxy_set_header X-Origin-Verify "";
    proxy_set_header CF-IPCountry "";
    proxy_set_header X-Vercel-IP-Country "";
    proxy_set_header Fly-Client-Country "";
    proxy_set_header X-AppEngine-Country "";
    proxy_set_header X-Client-Country "";
    proxy_buffering off;
    proxy_read_timeout 3600s;
    proxy_send_timeout 3600s;
}
EOF

cat <<'EOF' > /etc/nginx/conf.d/metamorph.conf
server {
    listen 80 default_server;
    server_name _;

    include /etc/nginx/snippets/metamorph-proxy.conf;
}
EOF

if [ ! -f /etc/nginx/conf.d/upstream.conf ]; then
  cat <<'EOF' > /etc/nginx/conf.d/upstream.conf
upstream metamorph_api {
    server 127.0.0.1:3001;
    keepalive 32;
    keepalive_timeout 5s;
}
EOF
fi

nginx -t
systemctl enable --now nginx

RDS_CA_BUNDLE="/etc/metamorph/rds-global-bundle.pem"
if [ ! -s "$RDS_CA_BUNDLE" ]; then
  curl -fsSL "https://truststore.pki.rds.amazonaws.com/global/global-bundle.pem" -o "${RDS_CA_BUNDLE}.tmp"
  chmod 644 "${RDS_CA_BUNDLE}.tmp"
  mv "${RDS_CA_BUNDLE}.tmp" "$RDS_CA_BUNDLE"
fi

aws ecr get-login-password --region "$AWS_REGION" | docker login --username AWS --password-stdin "$ECR_REGISTRY"
docker pull "$IMAGE_URI"

DB_SECRET_JSON="$(aws secretsmanager get-secret-value --region "$AWS_REGION" --secret-id "$DB_SECRET_ARN" --query SecretString --output text)"
APP_SECRET_JSON="$(aws secretsmanager get-secret-value --region "$AWS_REGION" --secret-id "$APP_SECRET_ID" --query SecretString --output text 2>/dev/null || echo '{}')"

PGHOST="$(jq -r '.host // empty' <<< "$DB_SECRET_JSON")"
PGPORT="$(jq -r '.port // 5432' <<< "$DB_SECRET_JSON")"
PGUSER="$(jq -r '.username // empty' <<< "$DB_SECRET_JSON")"
PGPASSWORD="$(jq -r '.password // empty' <<< "$DB_SECRET_JSON")"
PGDATABASE="$(jq -r '.dbname // "metamorph"' <<< "$DB_SECRET_JSON")"
PGPASSWORD_ENC="$(jq -rn --arg v "$PGPASSWORD" '$v|@uri')"
DATABASE_URL="postgresql://${PGUSER}:${PGPASSWORD_ENC}@${PGHOST}:${PGPORT}/${PGDATABASE}?sslmode=require"

RESOLVED_ORIGINS="$(jq -r '.BETTER_AUTH_TRUSTED_ORIGINS // empty' <<< "$APP_SECRET_JSON")"
if [ -z "$RESOLVED_ORIGINS" ]; then
  RESOLVED_ORIGINS="${BETTER_AUTH_TRUSTED_ORIGINS:-}"
fi

BETTER_AUTH_SECRET_VAL="$(jq -r '.BETTER_AUTH_SECRET // empty' <<< "$APP_SECRET_JSON")"
if [ -z "$BETTER_AUTH_SECRET_VAL" ]; then
  echo "Warning: BETTER_AUTH_SECRET is missing in Secrets Manager secret $APP_SECRET_ID" >&2
fi

RESOLVED_JWKS_URL="$(jq -r '.ENGINE_JWT_JWKS_URL // empty' <<< "$APP_SECRET_JSON")"
if [ -z "$RESOLVED_JWKS_URL" ]; then
  RESOLVED_JWKS_URL="${API_PUBLIC_URL}/.well-known/engine-jwks.json"
fi

COTURN_HOST_VAL="$(jq -r '.COTURN_HOST // empty' <<< "$APP_SECRET_JSON")"
if [ -z "$COTURN_HOST_VAL" ]; then
  COTURN_HOST_VAL="${COTURN_EXTERNAL_IP:-}"
fi

COTURN_PORT_VAL="$(jq -r '.COTURN_PORT // empty' <<< "$APP_SECRET_JSON")"
if [ -z "$COTURN_PORT_VAL" ]; then
  COTURN_PORT_VAL="${COTURN_PORT:-3478}"
fi

COTURN_SECRET_VAL="$(jq -r '.COTURN_SECRET // empty' <<< "$APP_SECRET_JSON")"
if [ -z "$COTURN_SECRET_VAL" ] && [ -n "$BETTER_AUTH_SECRET_VAL" ]; then
  COTURN_SECRET_VAL="$(printf '%s' "metamorph-coturn-v1" | openssl dgst -sha256 -hmac "$BETTER_AUTH_SECRET_VAL" | awk '{print $NF}')"
fi

COTURN_MIN_PORT_VAL="${COTURN_MIN_PORT:-49152}"
COTURN_MAX_PORT_VAL="${COTURN_MAX_PORT:-50152}"

# Run co-located hardened coturn container when COTURN_HOST targets this EC2 Elastic IP
if [ -n "${COTURN_EXTERNAL_IP:-}" ] && [ "$COTURN_HOST_VAL" = "$COTURN_EXTERNAL_IP" ] && [ -n "$COTURN_SECRET_VAL" ]; then
  IMDS_TOKEN="$(curl -fsSL -X PUT "http://169.254.169.254/latest/api/token" -H "X-aws-ec2-metadata-token-ttl-seconds: 60")"
  PRIVATE_IP="$(curl -fsSL -H "X-aws-ec2-metadata-token: ${IMDS_TOKEN}" "http://169.254.169.254/latest/meta-data/local-ipv4")"

  TURN_CONF_TMP="/etc/metamorph/turnserver.conf.tmp"
  TURN_CONF="/etc/metamorph/turnserver.conf"
  umask 077
  cat > "$TURN_CONF_TMP" <<TURNEOF
listening-port=${COTURN_PORT_VAL}
listening-ip=0.0.0.0
relay-ip=${PRIVATE_IP}
external-ip=${COTURN_EXTERNAL_IP}/${PRIVATE_IP}
min-port=${COTURN_MIN_PORT_VAL}
max-port=${COTURN_MAX_PORT_VAL}
realm=metamorph.live
fingerprint
use-auth-secret
static-auth-secret=${COTURN_SECRET_VAL}
no-cli
no-tls
no-dtls
no-multicast-peers
pidfile=/var/tmp/turnserver.pid
denied-peer-ip=0.0.0.0-0.255.255.255
denied-peer-ip=10.0.0.0-10.255.255.255
denied-peer-ip=100.64.0.0-100.127.255.255
denied-peer-ip=127.0.0.0-127.255.255.255
denied-peer-ip=169.254.0.0-169.254.255.255
denied-peer-ip=172.16.0.0-172.31.255.255
denied-peer-ip=192.0.0.0-192.0.0.255
denied-peer-ip=192.0.2.0-192.0.2.255
denied-peer-ip=192.88.99.0-192.88.99.255
denied-peer-ip=192.168.0.0-192.168.255.255
denied-peer-ip=198.18.0.0-198.19.255.255
denied-peer-ip=198.51.100.0-198.51.100.255
denied-peer-ip=203.0.113.0-203.0.113.255
denied-peer-ip=224.0.0.0-255.255.255.255
denied-peer-ip=::1
denied-peer-ip=fc00::-fdff:ffff:ffff:ffff:ffff:ffff:ffff:ffff
denied-peer-ip=fe80::-febf:ffff:ffff:ffff:ffff:ffff:ffff:ffff
log-file=stdout
TURNEOF
  chown 65534:65534 "$TURN_CONF_TMP"
  chmod 600 "$TURN_CONF_TMP"

  NEW_TURN_HASH="$(sha256sum "$TURN_CONF_TMP" | awk '{print $1}')"
  OLD_TURN_HASH="$(sha256sum "$TURN_CONF" 2>/dev/null | awk '{print $1}' || true)"
  mv "$TURN_CONF_TMP" "$TURN_CONF"

  COTURN_IMAGE="coturn/coturn:4.6-alpine"
  docker pull "$COTURN_IMAGE"
  DESIRED_COTURN_IMAGE_ID="$(docker image inspect --format '{{.Id}}' "$COTURN_IMAGE")"
  RUNNING_COTURN_IMAGE_ID="$(docker inspect --format '{{.Image}}' metamorph-coturn 2>/dev/null || true)"
  COTURN_RUNNING="$(docker inspect --format '{{.State.Running}}' metamorph-coturn 2>/dev/null || echo false)"

  if [ "$COTURN_RUNNING" = "true" ] \
    && [ "$NEW_TURN_HASH" = "$OLD_TURN_HASH" ] \
    && [ "$RUNNING_COTURN_IMAGE_ID" = "$DESIRED_COTURN_IMAGE_ID" ]; then
    echo "coturn config and image unchanged; keeping running metamorph-coturn container"
  else
    docker rm -f metamorph-coturn >/dev/null 2>&1 || true
    docker run -d \
      --name metamorph-coturn \
      --init \
      --restart unless-stopped \
      --network host \
      --user 65534:65534 \
      -v "${TURN_CONF}:/etc/coturn/turnserver.conf:ro" \
      --log-driver awslogs \
      --log-opt awslogs-region="$AWS_REGION" \
      --log-opt awslogs-group="$LOG_GROUP_NAME" \
      --log-opt awslogs-stream="coturn-$(date -u +%Y%m%dT%H%M%SZ)" \
      "$COTURN_IMAGE" \
      -c /etc/coturn/turnserver.conf
  fi
else
  docker rm -f metamorph-coturn >/dev/null 2>&1 || true
fi

RESOLVED_ALLOWED_ASSET_HOSTS="$(jq -r '.ENGINE_ALLOWED_ASSET_HOSTS // empty' <<< "$APP_SECRET_JSON")"
if [ -z "$RESOLVED_ALLOWED_ASSET_HOSTS" ] && [ -n "${S3_BUCKET:-}" ]; then
  RESOLVED_ALLOWED_ASSET_HOSTS="${S3_BUCKET}.s3.${S3_REGION}.amazonaws.com,${S3_BUCKET}.s3.amazonaws.com"
fi

ENV_TMP="/etc/metamorph/app.env.tmp"
ENV_FILE="/etc/metamorph/app.env"
umask 077
cat > "$ENV_TMP" <<ENVEOF
PORT=3001
NODE_ENV=production
NODE_EXTRA_CA_CERTS=$RDS_CA_BUNDLE
AWS_REGION=$AWS_REGION
DATABASE_URL=$DATABASE_URL
API_PUBLIC_URL=$API_PUBLIC_URL
BETTER_AUTH_URL=$BETTER_AUTH_URL
BETTER_AUTH_TRUSTED_ORIGINS=$RESOLVED_ORIGINS
BETTER_AUTH_SECRET=$BETTER_AUTH_SECRET_VAL
JWT_ISSUER=$API_PUBLIC_URL
JWT_AUDIENCE=$API_PUBLIC_URL
ENGINE_JWT_JWKS_URL=$RESOLVED_JWKS_URL
ENGINE_ALLOWED_ASSET_HOSTS=$RESOLVED_ALLOWED_ASSET_HOSTS
S3_BUCKET=$S3_BUCKET
S3_REGION=$S3_REGION
COTURN_HOST=$COTURN_HOST_VAL
COTURN_PORT=$COTURN_PORT_VAL
COTURN_SECRET=$COTURN_SECRET_VAL
ENVEOF

{
  for key in \
    GOOGLE_CLIENT_ID GOOGLE_CLIENT_SECRET \
    JWT_EXPIRATION_TIME ENGINE_JWT_PRIVATE_KEY \
    COTURN_TLS_PORT COTURN_TTL_SECONDS COTURN_REGIONAL_HOSTS WEBRTC_STUN_URLS \
    ENGINE_IMAGE_REPO ENGINE_IMAGE_TAG \
    ENGINE_STARTUP_IDLE_TIMEOUT_S ENGINE_DISCONNECT_TIMEOUT_S \
    ORCHESTRATOR_PROVIDERS ORCHESTRATOR_ALLOW_OVERRIDES \
    ORCHESTRATOR_STARTUP_TIMEOUT_S ORCHESTRATOR_READINESS_POLL_INTERVAL_MS \
    ORCHESTRATOR_MAX_SESSION_DURATION_S ORCHESTRATOR_RECONCILE_INTERVAL_S \
    ORCHESTRATOR_ORPHAN_GRACE_PERIOD_S ORCHESTRATOR_WEBHOOK_BASE_URL \
    ORCHESTRATOR_WARM_POOL_MAX_STOPPED ORCHESTRATOR_WARM_POOL_TTL_S \
    VASTAI_API_KEY VASTAI_API_URL VASTAI_MAX_PRICE_PER_HR \
    VASTAI_MIN_INET_DOWN_MBPS VASTAI_MIN_INET_UP_MBPS VASTAI_MIN_DISK_BW_MBPS VASTAI_MAX_INET_DOWN_COST_PER_GB \
    VASTAI_MIN_PCIE_BW_GBPS VASTAI_MIN_CPU_RAM_GB VASTAI_MIN_COMPUTE_CAP \
    VASTAI_EXPECTED_SESSION_HOURS VASTAI_PREFERRED_REGIONS \
    HF_TOKEN; do
    val="$(jq -r --arg k "$key" '.[$k] // empty' <<< "$APP_SECRET_JSON")"
    if [ -n "$val" ]; then
      val="${val//$'\n'/\\n}"
      printf '%s=%s\n' "$key" "$val"
    fi
  done
} >> "$ENV_TMP"
chmod 600 "$ENV_TMP"
mv "$ENV_TMP" "$ENV_FILE"

docker run --rm \
  --init \
  --env-file "$ENV_FILE" \
  -v "${RDS_CA_BUNDLE}:${RDS_CA_BUNDLE}:ro" \
  --log-driver awslogs \
  --log-opt awslogs-region="$AWS_REGION" \
  --log-opt awslogs-group="$LOG_GROUP_NAME" \
  --log-opt awslogs-stream="migrate-$(date -u +%Y%m%dT%H%M%SZ)" \
  "$IMAGE_URI" \
  node dist/db/migrate.js

CURRENT_SLOT=""
if grep -q '127.0.0.1:3001' /etc/nginx/conf.d/upstream.conf 2>/dev/null && docker ps --format '{{.Names}}' | grep -qx 'metamorph-api-blue'; then
  CURRENT_SLOT="blue"
  TARGET_SLOT="green"
  TARGET_PORT="3002"
elif grep -q '127.0.0.1:3002' /etc/nginx/conf.d/upstream.conf 2>/dev/null && docker ps --format '{{.Names}}' | grep -qx 'metamorph-api-green'; then
  CURRENT_SLOT="green"
  TARGET_SLOT="blue"
  TARGET_PORT="3001"
else
  TARGET_SLOT="blue"
  TARGET_PORT="3001"
  if docker ps --format '{{.Names}}' | grep -qx 'metamorph-api-blue'; then
    CURRENT_SLOT="blue"
    TARGET_SLOT="green"
    TARGET_PORT="3002"
  elif docker ps --format '{{.Names}}' | grep -qx 'metamorph-api-green'; then
    CURRENT_SLOT="green"
  fi
fi

TARGET_CONTAINER="metamorph-api-$TARGET_SLOT"
docker rm -f "$TARGET_CONTAINER" >/dev/null 2>&1 || true

docker run -d \
  --name "$TARGET_CONTAINER" \
  --init \
  --restart unless-stopped \
  --env-file "$ENV_FILE" \
  -v "${RDS_CA_BUNDLE}:${RDS_CA_BUNDLE}:ro" \
  --log-driver awslogs \
  --log-opt awslogs-region="$AWS_REGION" \
  --log-opt awslogs-group="$LOG_GROUP_NAME" \
  --log-opt awslogs-stream="api-${TARGET_SLOT}-$(date -u +%Y%m%dT%H%M%SZ)" \
  -p "127.0.0.1:${TARGET_PORT}:3001" \
  "$IMAGE_URI"

HEALTHY=0
for i in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:${TARGET_PORT}/health" >/dev/null; then
    HEALTHY=1
    break
  fi
  if ! docker ps --format '{{.Names}}' | grep -qx "$TARGET_CONTAINER"; then
    echo "Container $TARGET_CONTAINER exited unexpectedly" >&2
    break
  fi
  sleep 2
done

if [ "$HEALTHY" -ne 1 ]; then
  echo "Health check failed for $TARGET_CONTAINER on port $TARGET_PORT" >&2
  docker logs --tail 100 "$TARGET_CONTAINER" 2>&1 || true
  docker rm -f "$TARGET_CONTAINER" >/dev/null 2>&1 || true
  exit 1
fi

cat > /etc/nginx/conf.d/upstream.conf.tmp <<NGXEOF
upstream metamorph_api {
    server 127.0.0.1:${TARGET_PORT};
    keepalive 32;
    keepalive_timeout 5s;
}
NGXEOF
mv /etc/nginx/conf.d/upstream.conf.tmp /etc/nginx/conf.d/upstream.conf
nginx -t
systemctl reload nginx

if [ -n "$CURRENT_SLOT" ] && [ "$CURRENT_SLOT" != "$TARGET_SLOT" ]; then
  OLD_CONTAINER="metamorph-api-$CURRENT_SLOT"
  docker stop --time 30 "$OLD_CONTAINER" >/dev/null 2>&1 || true
  docker rm -f "$OLD_CONTAINER" >/dev/null 2>&1 || true
fi

docker image prune -af >/dev/null 2>&1 || true
