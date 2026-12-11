#!/usr/bin/env bash
# Build a native macOS stay-open app & folder droplet ("Pictures Gallery.app"):
#   - Double-click: starts gallery_server.py (if not running) and opens http://127.0.0.1:8765
#   - Click Dock icon (reopen): opens http://127.0.0.1:8765
#   - Right-click -> Quit (or Cmd+Q): gracefully shuts down gallery_server.py (SIGTERM)
#   - Drag & drop a folder onto the icon: switches the server to that folder
#
# Usage:
#   ./make-macos-app.sh [LIBRARY_ROOT] [APP_OUT_PATH]
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DEFAULT_ROOT="${1:-$HOME/Pictures}"
if [[ -n "${2:-}" ]]; then
    APP_OUT="$2"
elif [[ -w "/Applications" ]]; then
    APP_OUT="/Applications/Pictures Gallery.app"
else
    APP_OUT="$HOME/Applications/Pictures Gallery.app"
fi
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

on stopGallery()
    set stopCmd to "PORT=" & quoted form of serverPort & "; " & ¬
        "PIDFILE=/tmp/pictures-gallery.pid; " & ¬
        "if [ -f \"\$PIDFILE\" ]; then " & ¬
        "  PID=\$(cat \"\$PIDFILE\" 2>/dev/null || true); " & ¬
        "  if [ -n \"\$PID\" ]; then /bin/kill -TERM \"\$PID\" 2>/dev/null || true; fi; " & ¬
        "  rm -f \"\$PIDFILE\"; " & ¬
        "fi; " & ¬
        "PIDS=\$(/usr/sbin/lsof -iTCP:\"\$PORT\" -sTCP:LISTEN -t 2>/dev/null || true); " & ¬
        "if [ -n \"\$PIDS\" ]; then /bin/kill -TERM \$PIDS 2>/dev/null || true; fi"
    try
        do shell script stopCmd
    end try
end stopGallery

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
        "  if [ -n \"\$PIDS\" ]; then /bin/kill -TERM \$PIDS 2>/dev/null || true; /bin/sleep 0.4; fi; " & ¬
        "fi; " & ¬
        "if ! /usr/sbin/lsof -iTCP:\"\$PORT\" -sTCP:LISTEN -t >/dev/null 2>&1; then " & ¬
        "  \"\$PY\" -c 'import os, subprocess, sys; root, py, srv = sys.argv[1:4]; env = os.environ.copy(); env[\"PICTURES_ROOT\"] = root; log = open(\"/tmp/pictures-gallery.log\", \"wb\"); p = subprocess.Popen([py, srv], cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True); open(\"/tmp/pictures-gallery.pid\", \"w\").write(str(p.pid))' \"\$ROOT\" \"\$PY\" \"\$SRV\"; " & ¬
        "  for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do " & ¬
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

on reopen
    launchGallery(defaultRoot, false)
end reopen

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

on quit
    stopGallery()
    continue quit
end quit
EOF

osacompile -s -o "$APP_OUT" "$TMP_SCPT"

# Install custom app icon if available (assets/app-icon.png or $PICTURES_ICON)
ICON_SRC="${PICTURES_ICON:-${SCRIPT_DIR}/assets/app-icon.png}"
if [[ -f "$ICON_SRC" ]]; then
    ICON_TMP="$(mktemp -d /tmp/pictures_iconset.XXXXXX)"
    ICONSET="${ICON_TMP}/droplet.iconset"
    mkdir -p "$ICONSET"
    for spec in "16:icon_16x16.png" "32:icon_16x16@2x.png" "32:icon_32x32.png" "64:icon_32x32@2x.png" \
                "128:icon_128x128.png" "256:icon_128x128@2x.png" "256:icon_256x256.png" "512:icon_256x256@2x.png" \
                "512:icon_512x512.png"; do
        sz="${spec%%:*}"
        nm="${spec#*:}"
        /usr/bin/sips -z "$sz" "$sz" "$ICON_SRC" --out "${ICONSET}/${nm}" >/dev/null 2>&1
    done
    /usr/bin/iconutil -c icns "$ICONSET" -o "${APP_OUT}/Contents/Resources/droplet.icns"
    rm -rf "$ICON_TMP"
    rm -f "${APP_OUT}/Contents/Resources/Assets.car"
    /usr/bin/plutil -remove CFBundleIconName "${APP_OUT}/Contents/Info.plist" 2>/dev/null || true
    /usr/bin/codesign --force --deep --sign - "$APP_OUT" >/dev/null 2>&1 || true
fi

touch "$APP_OUT"
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$APP_OUT" >/dev/null 2>&1 || true

echo "Built (stay-open): $APP_OUT"
echo "  Default library: $DEFAULT_ROOT"
echo "  Python:          $PYTHON_BIN"
echo "  Server script:   $SERVER_SCRIPT"
echo "  Icon:            $([[ -f "$ICON_SRC" ]] && echo "$ICON_SRC" || echo "(default)")"
echo "  URL:             http://127.0.0.1:${PORT}"
