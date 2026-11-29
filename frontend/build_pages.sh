#!/usr/bin/env bash
# Cloudflare Pages build command for the "lipscribe" project (docs/PAGES_AUTO_DEPLOY.md):
#   Build command: bash frontend/build_pages.sh      Build output directory: frontend
#
# Points the page at the Alienware's current quick-tunnel address: reads backend_url.txt from the
# backend-url branch (pushed by backend/publish_backend_url.sh) and appends it to frontend/config.js.
# Never fails the build: with no valid address the page deploys as it is and says it is not connected.
set -u
cd "$(dirname "$0")/.." || exit 0
REPO="https://github.com/coleRodneyMigisha/cv_project_LipScribe.git"
u=""
if [ -f backend_url.txt ]; then
  u=$(head -n 1 backend_url.txt)
elif GIT_TERMINAL_PROMPT=0 timeout 60 git fetch -q --depth=1 "$REPO" backend-url 2>/dev/null; then
  u=$(git show FETCH_HEAD:backend_url.txt 2>/dev/null | head -n 1)
fi
if [[ "$u" =~ ^https://[a-z0-9-]+\.trycloudflare\.com$ ]]; then
  printf "\n// Added by frontend/build_pages.sh from the backend-url branch.\nwindow.LIPSCRIBE_BACKEND = window.LIPSCRIBE_BACKEND || '%s';\n" "wss://${u#https://}/ws/live" >> frontend/config.js
  echo "build_pages.sh: backend for the page: $u"
else
  echo "build_pages.sh: no valid backend address on the backend-url branch; the page will say it is not connected"
fi
exit 0
