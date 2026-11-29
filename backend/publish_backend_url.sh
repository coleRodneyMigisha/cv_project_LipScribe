#!/usr/bin/env bash
# Tell https://lipscribe.pages.dev which backend to use (docs/PAGES_AUTO_DEPLOY.md).
#
#   bash backend/publish_backend_url.sh https://NAME.trycloudflare.com
#
# Pushes one commit to the backend-url branch: the latest main plus a file, backend_url.txt, holding the
# address. That push runs .github/workflows/deploy-pages.yml, which writes the address into config.js and
# uploads the page to Cloudflare Pages. The working tree, the index and the checked-out branch are not
# touched (the commit is built with git plumbing), so this is safe to run from the live checkout.
# Called by backend/run_local.sh whenever the quick-tunnel address changes.
set -euo pipefail
cd "$(dirname "$0")/.."
u="${1:?usage: publish_backend_url.sh https://NAME.trycloudflare.com}"
if [[ ! "$u" =~ ^https://[a-z0-9-]+\.trycloudflare\.com$ ]]; then
  echo "publish_backend_url.sh: not a quick-tunnel address: $u" >&2
  exit 1
fi
git fetch -q origin main
blob=$(printf '%s\n' "$u" | git hash-object -w --stdin)
tree=$({ git ls-tree origin/main | grep -v $'\tbackend_url.txt$' || true; printf '100644 blob %s\tbackend_url.txt\n' "$blob"; } | git mktree)
export GIT_AUTHOR_NAME="LipScribe Alienware" GIT_AUTHOR_EMAIL="alienware@lipscribe.invalid"
export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME" GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"
commit=$(git commit-tree "$tree" -p origin/main -m "Backend address for lipscribe.pages.dev: $u")
git push -q -f origin "$commit:refs/heads/backend-url"
echo "$(date '+%F %T') published $u to the backend-url branch ($(git rev-parse --short "$commit"))"
