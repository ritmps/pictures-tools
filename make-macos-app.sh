#!/usr/bin/env bash
# Build a native macOS double-clickable app / folder droplet ("Pictures Gallery.app")
# that starts gallery_server.py if not already running and opens http://127.0.0.1:8765.
#
# Usage:
#   ./make-macos-app.sh [LIBRARY_ROOT] [APP_OUT_PATH]
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DEFAULT_ROOT="${1:-$HOME/Pictures}"
APP_OUT="${2:-$HOME/Applications/Pictures Gallery.app}"
PYTHON_BIN="${PICTURES_PYTHON:-$HOME/.venvs/pictures-tools/bin/python}"
SERVER_SCRIPT="${SCRIPT_DIR}/gallery_server.py"
PORT="${PICTURES_PORT:-8765}"

mkdir -p "$(dirname "$APP_OUT")"
rm -rf "$APP_OUT"

TMP_SCPT="$(mktemp /tmp/pictures_gallery_app.XXXXXX.applescript)"
trap 'rm -f "$TMP_SCPT"' EXIT

cat > "$TMP_SCPT" <<EOF
property defaultRoot : "${DEFAULT_ROOT}"
property pythonBin : "${PYTHON_BIN}"
property serverScript : "${SERVER_SCRIPT}"
property serverPort : "${PORT}"

on launchGallery(targetRoot, forceRestart)
    set restartFlag to "0"
    if forceRestart then set restartFlag to "1"
    set cmd to "ROOT=" & quoted form of targetRoot & "; " & ¬
        "PY=" & quoted form of pythonBin & "; " & ¬
        "SRV=" & quoted form of serverScript & "; " & ¬
        "PORT=" & quoted form of serverPort & "; " & ¬
        "RESTART=" & restartFlag & "; " & ¬
        "URL=\"http://127.0.0.1:\${PORT}\"; " & ¬
        "if [ ! -x \"\$PY\" ]; then echo \"Missing Python venv: \$PY\"; exit 2; fi; " & ¬
        "if [ ! -d \"\$ROOT\" ]; then echo \"Library folder not found: \$ROOT\"; exit 3; fi; " & ¬
        "if [ -f \"\$ROOT/_Tools/gallery_server.py\" ]; then SRV=\"\$ROOT/_Tools/gallery_server.py\"; fi; " & ¬
        "if [ \"\$RESTART\" = \"1\" ]; then " & ¬
        "  PIDS=\$(/usr/sbin/lsof -iTCP:\"\$PORT\" -sTCP:LISTEN -t 2>/dev/null || true); " & ¬
        "  if [ -n \"\$PIDS\" ]; then /bin/kill \$PIDS 2>/dev/null || true; /bin/sleep 0.3; fi; " & ¬
        "fi; " & ¬
        "if ! /usr/sbin/lsof -iTCP:\"\$PORT\" -sTCP:LISTEN -t >/dev/null 2>&1; then " & ¬
        "  (cd \"\$ROOT\" && PICTURES_ROOT=\"\$ROOT\" nohup \"\$PY\" \"\$SRV\" >/tmp/pictures-gallery.log 2>&1 </dev/null &); " & ¬
        "  for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do " & ¬
        "    if /usr/bin/curl --noproxy '*' -sf \"\$URL/\" >/dev/null 2>&1; then break; fi; " & ¬
        "    /bin/sleep 0.25; " & ¬
        "  done; " & ¬
        "fi; " & ¬
        "if ! /usr/bin/curl --noproxy '*' -sf \"\$URL/\" >/dev/null 2>&1; then " & ¬
        "  echo \"Server failed to start on \$URL. Check /tmp/pictures-gallery.log\"; exit 4; " & ¬
        "fi; " & ¬
        "/usr/bin/open \"\$URL\""
    try
        do shell script cmd
    on error errMsg
        display alert "Pictures Gallery" message errMsg as critical
    end try
end launchGallery

on run
    launchGallery(defaultRoot, false)
end run

on open droppedItems
    if (count of droppedItems) > 0 then
        set firstPath to POSIX path of (item 1 of droppedItems)
        if firstPath ends with "/" and length of firstPath > 1 then
            set firstPath to text 1 thru -2 of firstPath
        end if
        launchGallery(firstPath, true)
    else
        launchGallery(defaultRoot, false)
    end if
end open
EOF

osacompile -o "$APP_OUT" "$TMP_SCPT"
echo "Built: $APP_OUT"
echo "  Default library: $DEFAULT_ROOT"
echo "  Python:          $PYTHON_BIN"
echo "  Server script:   $SERVER_SCRIPT"
echo "  URL:             http://127.0.0.1:${PORT}"
