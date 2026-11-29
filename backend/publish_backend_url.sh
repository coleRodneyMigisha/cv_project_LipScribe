#!/usr/bin/env bash
# Point https://lipscribe.pages.dev at a new quick-tunnel address (docs/PAGES_AUTO_DEPLOY.md).
#
#   bash backend/publish_backend_url.sh https://NAME.trycloudflare.com
#
# 1. Pushes the address to the backend-url branch: a one-file branch (backend_url.txt only), so the Pages
#    build fetches it in a moment. Built with git plumbing, so the working tree, the index and the checked-out branch are not touched
#    (safe to run from the live checkout). Skipped when the branch already holds this address.
# 2. Calls the Pages deploy hook kept in ~/.config/lipscribe/pages_deploy_hook (a private URL, never in
#    git), so Cloudflare rebuilds the production site; frontend/build_pages.sh then reads the address.
# Exits non-zero if either step fails or the hook file is missing, so backend/run_local.sh tries again
# on its next run (every 5 minutes from cron).
set -euo pipefail
cd "$(dirname "$0")/.."
u="${1:?usage: publish_backend_url.sh https://NAME.trycloudflare.com}"
HOOK_FILE="${LIPSCRIBE_HOOK_FILE:-$HOME/.config/lipscribe/pages_deploy_hook}"
if [[ ! "$u" =~ ^https://[a-z0-9-]+\.trycloudflare\.com$ ]]; then
  echo "publish_backend_url.sh: not a quick-tunnel address: $u" >&2
  exit 1
fi

current=""
if git fetch -q origin backend-url 2>/dev/null; then
  current=$(git show FETCH_HEAD:backend_url.txt 2>/dev/null | head -n 1 || true)
fi
if [ "$current" != "$u" ]; then
  blob=$(printf '%s\n' "$u" | git hash-object -w --stdin)
  tree=$(printf '100644 blob %s\tbackend_url.txt\n' "$blob" | git mktree)
  export GIT_AUTHOR_NAME="LipScribe Alienware" GIT_AUTHOR_EMAIL="alienware@lipscribe.invalid"
  export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME" GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"
  commit=$(git commit-tree "$tree" -m "Backend address for lipscribe.pages.dev: $u")
  git push -q -f origin "$commit:refs/heads/backend-url"
  echo "$(date '+%F %T') pushed $u to the backend-url branch ($(git rev-parse --short "$commit"))"
fi

if [ ! -s "$HOOK_FILE" ]; then
  echo "$(date '+%F %T') no Pages deploy hook in $HOOK_FILE yet; lipscribe.pages.dev not rebuilt (will retry)" >&2
  exit 3
fi
code=$(curl -s -o /dev/null -w '%{http_code}' -m 30 -X POST "$(head -n 1 "$HOOK_FILE")" || echo 000)
if [ "$code" != "200" ]; then
  echo "$(date '+%F %T') Pages deploy hook returned HTTP $code; will retry" >&2
  exit 4
fi
echo "$(date '+%F %T') asked Cloudflare to rebuild lipscribe.pages.dev for $u"
