# lipscribe.pages.dev with a working backend, automatically

Anyone can type **https://lipscribe.pages.dev** and use LipScribe. Nobody has to send `?backend=` or
`?code=` links any more.

**Access code:** off since 29 Nov 2026 (open access: `.demo_code` on the Alienware is empty). If a code
is set again, the page asks for it once and remembers it. See "Day to day" below.

## How it works

```
Alienware (~/Desktop/cv_project_LipScribe)                    GitHub                  Cloudflare Pages ("lipscribe")
backend on 127.0.0.1:8800 ── quick tunnel ── https://NAME.trycloudflare.com
backend/run_local.sh (cron, every 5 min)
  └ address changed? → backend/publish_backend_url.sh
        1. push ─────────────────────────────────────────▶ branch backend-url
                                                            (one file: backend_url.txt)
        2. POST the deploy hook ──────────────────────────────────────────────────▶ rebuild main:
                                                                                     bash frontend/build_pages.sh
                                                                                     reads backend-url, writes the
                                                                                     address into config.js
```

1. The Pages project is connected to this repository (Cloudflare's Git integration). Every push to
   `main` rebuilds the site, and every pull request gets a preview.
2. The build command, `bash frontend/build_pages.sh`, reads the Alienware's current address from the
   `backend-url` branch and adds it to `config.js`. If there is no valid address, the build still
   succeeds and the page says it is not connected.
3. The quick tunnel gets a new random address whenever it restarts (after a reboot, or if it dies).
   `backend/run_local.sh` notices the change and runs `backend/publish_backend_url.sh`. That script
   pushes the address to `backend-url`, without touching the live checkout, then calls the Pages
   **deploy hook**. The hook is a private URL that tells Cloudflare to rebuild production.
4. If anything fails (no internet, GitHub down, the hook not set up yet), `run_local.sh` tries again on
   its next run, every 5 minutes.

No API tokens or GitHub secrets are involved. The only secret is the deploy hook URL, kept on the
Alienware in `~/.config/lipscribe/pages_deploy_hook`, readable only by the Lipscribe-team account.

---

## Part 1: Isabelle (Cloudflare dashboard), about 5 minutes, once

You own the `lipscribe` Pages project. Cloudflare sometimes renames menu items, so look for the
closest match. Do this **after pull request #84 is merged** into `main`. Before that, the build
script does not exist on `main`, and builds would fail (the site would keep its last good version).

### 1. Set the build command

1. Sign in at https://dash.cloudflare.com → **Workers & Pages** → **lipscribe** → **Settings**.
2. Find **Build configuration** (under **Build** or **Builds & deployments**) and press **Edit**.
3. Set:
   - **Framework preset:** None
   - **Build command:** `bash frontend/build_pages.sh`
   - **Build output directory:** `frontend` (it should already say this; keep it)
   - **Root directory:** leave as it is (empty)
4. Press **Save**.

### 2. Create the deploy hook

1. On the same **Settings** page, find **Deploy hooks** and press **Add deploy hook**.
2. **Name:** `alienware-tunnel`. **Branch:** `main`. Press **Save**.
3. Copy the URL it shows. It looks like
   `https://api.cloudflare.com/client/v4/pages/webhooks/deploy_hooks/<long id>`.

Anyone with this URL can make Cloudflare rebuild the site. They cannot change the site, but treat the
URL as private. If it ever leaks, delete the hook and make a new one (then repeat Part 2).

### 3. No preview builds for the address branch

The `backend-url` branch holds only the address file, so Cloudflare's preview build of it fails each time
the address changes. That harms nothing (production is unaffected), but it clutters the dashboard and
may email you. Switch it off: **Settings** → **Branch control** (or **Preview branches**) →
**Custom branches** → add `backend-url` to **Exclude**.

### 4. Send the hook URL to Cole privately

Send it in a **private** message (not the group chat, not an issue or pull request). Delete the
message once Cole confirms Part 2 worked.

That is all. You will not need to come back to this. It keeps working through reboots and new tunnel
addresses, and pushes to `main` keep deploying as before.

---

## Part 2: Cole (Alienware), about 2 minutes, once

Store the hook URL on the Alienware, readable only by its account. Paste the URL, press Enter, then
Ctrl-D:

```bash
ssh alienware 'umask 077; mkdir -p ~/.config/lipscribe; cat > ~/.config/lipscribe/pages_deploy_hook'
```

Then trigger the first rebuild instead of waiting up to 5 minutes for cron:

```bash
ssh alienware 'cd ~/Desktop/cv_project_LipScribe && bash backend/publish_backend_url.sh "$(cat .demo_url)" && cp .demo_url .demo_url_published'
```

It should end with "asked Cloudflare to rebuild lipscribe.pages.dev". In the Cloudflare dashboard,
the build log shows `build_pages.sh: backend for the page: https://NAME.trycloudflare.com`.

---

## Check that it works

1. Open https://lipscribe.pages.dev in a private window. The footer should show
   **Backend: NAME.trycloudflare.com** (the address in `.demo_url`), not "No backend set".
2. Press record. With open access there is no code prompt. If a code is set, the page asks for it
   once; it is in `~/Desktop/cv_project_LipScribe/.demo_code` on the Alienware.
3. Say a GRID sentence ("bin blue at f two now"). Both captions should appear.

## Day to day

| Situation | What happens | What to do |
|---|---|---|
| Alienware reboots | Within about 5 minutes the backend and a new tunnel start, and the site rebuilds with the new address (about 1 to 2 minutes) | Nothing. Anyone with the page open reloads it |
| Backend crashes | Cron restarts it within 5 minutes. The tunnel address stays the same | Nothing |
| The page shows "LipScribe is not connected yet" or "We can't reach the captioning server" | The tunnel moved and the rebuild has not finished, or the Alienware is off | Wait a minute and reload. If it persists, check the Alienware (below) |
| Someone merges a page change into `main` | Cloudflare rebuilds with the current address | Nothing |
| Open access (no code), the current setting | An empty `.demo_code` means the backend accepts everyone. Codes that browsers remember are ignored | `: > .demo_code`, then restart the backend (below) |
| Turn the code back on | The previous code is saved in `~/.config/lipscribe/demo_code.off` | `cp ~/.config/lipscribe/demo_code.off .demo_code` (or write a new code), then restart the backend. Everyone enters the code once |
| Restart only the backend (keeps the tunnel address) | | `kill "$(cat logs/demo_server.pid)" && bash backend/run_local.sh` |
| Take the site off the backend | | `touch .demo_no_publish` (stop updating the site) or `touch .demo_no_tunnel` (no public backend at all) |

## Checks on the Alienware

```bash
cd ~/Desktop/cv_project_LipScribe
cat .demo_url                          # current tunnel address
cat .demo_url_published                # the address the site was last rebuilt with (should match)
tail -5 logs/demo_up.log               # "pushed ..." / "asked Cloudflare to rebuild ..." / any retries
curl -s "$(cat .demo_url)/health"      # {"ok":true, ... all four models}
```

Rebuild by hand: `bash backend/publish_backend_url.sh "$(cat .demo_url)"`. In the dashboard, use
**Retry deployment** on the latest production deployment.

`.github/workflows/deploy-pages.yml` (an upload through GitHub Actions) is not used: Cloudflare's
own Git build deploys the site.
