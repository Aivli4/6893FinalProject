#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
POPULATION="${1:-1000}"
SEED="${2:-42}"
STATE="${3:-Massachusetts}"
TOOLS="$ROOT/tools"
OUT="$ROOT/data/synthea"
mkdir -p "$TOOLS" "$OUT"

if [ -n "${JAVA_HOME:-}" ] && [ -x "$JAVA_HOME/bin/java" ]; then
  JAVA="$JAVA_HOME/bin/java"
elif ls -d "$TOOLS"/jdk-17*/Contents/Home >/dev/null 2>&1; then
  JAVA="$(ls -d "$TOOLS"/jdk-17*/Contents/Home | head -1)/bin/java"
elif ls -d "$TOOLS"/jdk-17* >/dev/null 2>&1; then
  JAVA="$(ls -d "$TOOLS"/jdk-17* | head -1)/bin/java"
else
  case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) PLATFORM="mac/aarch64" ;;
    Darwin-x86_64) PLATFORM="mac/x64" ;;
    Linux-aarch64) PLATFORM="linux/aarch64" ;;
    *) PLATFORM="linux/x64" ;;
  esac
  curl -sSL -o "$TOOLS/jdk.tar.gz" "https://api.adoptium.net/v3/binary/latest/17/ga/$PLATFORM/jdk/hotspot/normal/eclipse"
  tar -xzf "$TOOLS/jdk.tar.gz" -C "$TOOLS"
  rm "$TOOLS/jdk.tar.gz"
  HOME_DIR="$(ls -d "$TOOLS"/jdk-17* | head -1)"
  if [ -d "$HOME_DIR/Contents/Home" ]; then HOME_DIR="$HOME_DIR/Contents/Home"; fi
  JAVA="$HOME_DIR/bin/java"
fi

JAR="$TOOLS/synthea-with-dependencies.jar"
if [ ! -f "$JAR" ]; then
  curl -sSL -o "$JAR" https://github.com/synthetichealth/synthea/releases/download/master-branch-latest/synthea-with-dependencies.jar
fi

cd "$TOOLS"
"$JAVA" -Xmx4g -jar "$JAR" \
  -p "$POPULATION" -s "$SEED" -cs "$SEED" -a 25-85 \
  --exporter.baseDirectory "$OUT" \
  --exporter.csv.export true \
  --exporter.fhir.export false \
  --exporter.hospital.fhir.export false \
  --exporter.practitioner.fhir.export false \
  --exporter.years_of_history 10 \
  "$STATE"
