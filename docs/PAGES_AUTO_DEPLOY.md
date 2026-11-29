# lipscribe.pages.dev with a working backend, automatically

Anyone can type **https://lipscribe.pages.dev** and use LipScribe. The page asks once for the access
code and remembers it. Nobody has to send `?backend=` or `?code=` links any more.

## How it works

```
Alienware (~/Desktop/cv_project_LipScribe)                 GitHub                         Cloudflare
backend on 127.0.0.1:8800 ── quick tunnel ── https://NAME.trycloudflare.com
backend/run_local.sh (cron, every 5 min)
  └ address changed? → backend/publish_backend_url.sh ──▶ branch backend-url  ──▶ deploy-pages.yml ──▶ lipscribe.pages.dev
                                                            (main + backend_url.txt)  writes config.js     (Pages project
                                                                                      and uploads          "lipscribe")
```

1. The quick tunnel gets a new random address whenever it restarts (after a reboot, or if it dies).
2. `backend/run_local.sh` notices the change and runs `backend/publish_backend_url.sh`. That script
   pushes one commit, the latest `main` plus a file `backend_url.txt` holding the address, to the
   `backend-url` branch. It never touches the checked-out branch or any file in the working tree.
3. That push runs `.github/workflows/deploy-pages.yml`. The workflow adds the address to `config.js`
   and uploads the page files to the Cloudflare Pages project `lipscribe`.
4. A push to `main` that changes the page also redeploys, reading the address from `backend-url`, so a
   page update never loses the backend.
5. If the push fails (no internet, GitHub down), `run_local.sh` tries again on its next run.

The upload needs a Cloudflare key, which lives in two GitHub repository secrets. Setting them up is a
one-time job. Isabelle owns the Pages project, so it is split between her (Part 1) and the repository
owner, Cole (Part 2). GitHub lets only the owner of a personal repository add secrets.

---

## Part 1: Isabelle (Cloudflare), about 5 minutes, once

You need the Cloudflare account that owns the `lipscribe` Pages project (the one you used for
`npx wrangler login`). Cloudflare sometimes renames menu items, so look for the closest match.

### 1. Create the API token

1. Sign in at https://dash.cloudflare.com.
2. Open your profile (top right) → **My Profile** → **API Tokens**.
3. Press **Create Token**. Under **Custom token**, press **Get started**.
4. **Token name:** `lipscribe-pages-github`
5. **Permissions:** one row, chosen from the three menus: **Account** → **Cloudflare Pages** → **Edit**.
   Add nothing else.
6. **Account Resources:** **Include** → your account (the one that has the `lipscribe` project).
7. Leave **Client IP Address Filtering** empty. GitHub's machines change address, so a filter would
   block them. For **TTL**, leave it empty or set an end date after the course ends (for example
   31 March 2027).
8. Press **Continue to summary**, then **Create Token**.
9. **Copy the token now.** Cloudflare shows it only once. If you lose it, delete it and make another.

This token can only upload Pages sites in your account. It cannot touch DNS, billing or anything else.

### 2. Find the account ID

In the dashboard, open **Workers & Pages**. The **Account ID** is in the right-hand column (press
**Click to copy**). It is also the long hex string in the dashboard address:
`https://dash.cloudflare.com/<ACCOUNT_ID>/...`. It is not secret on its own, but keep it with the token.

### 3. Send both to Cole privately

Send the token and the account ID to Cole in a **private** message (not the group chat, not an issue
or pull request). Once Cole confirms Part 2 worked, delete the message on both sides. The token then
exists only in GitHub's encrypted secrets.

Isabelle's part ends here. Nothing needs installing, and nothing has to be re-done when the
Alienware restarts.

---

## Part 2: Cole (GitHub), about 3 minutes, once

From any terminal with `gh` signed in as the repository owner. Each command waits for you to paste the
value, hidden, then press Enter:

```bash
gh secret set CLOUDFLARE_API_TOKEN  --repo coleRodneyMigisha/cv_project_LipScribe
gh secret set CLOUDFLARE_ACCOUNT_ID --repo coleRodneyMigisha/cv_project_LipScribe
gh secret list --repo coleRodneyMigisha/cv_project_LipScribe      # both names should be listed
```

In a browser instead: the repository → **Settings** → **Secrets and variables** → **Actions** →
**New repository secret**, once for each name. The names must match exactly.

Then run the deploy once by hand. The current address was already published before the secrets
existed, so nothing else will trigger an upload until the tunnel next moves:

```bash
gh workflow run deploy-pages.yml --repo coleRodneyMigisha/cv_project_LipScribe --ref main
gh run watch --repo coleRodneyMigisha/cv_project_LipScribe          # pick the deploy-pages run
```

The run's "Find the backend address" step prints the address, and "Upload to Cloudflare Pages" should
succeed. If the log says "Cloudflare secrets not set", a secret name is misspelt. If it says
"Authentication error", the token is wrong or lacks **Cloudflare Pages: Edit** on the right account.

---

## Check that it works

1. Open https://lipscribe.pages.dev in a private window. The footer should show
   **Backend: NAME.trycloudflare.com** (the address in `.demo_url`), not "No backend set".
2. Press record. The page asks for the access code; enter it. The code is in
   `~/Desktop/cv_project_LipScribe/.demo_code` on the Alienware, and the team already has it.
3. Say a GRID sentence ("bin blue at f two now"). Both captions should appear.

## Day to day

| Situation | What happens | What to do |
|---|---|---|
| Alienware reboots | Within about 5 minutes the backend and a new tunnel start, and the site redeploys with the new address (about 1 minute) | Nothing. Anyone with the page open reloads it |
| Backend crashes | Cron restarts it within 5 minutes. The tunnel address stays the same | Nothing |
| The page shows "LipScribe is not connected yet" or "We can't reach the captioning server" | The tunnel moved and the redeploy has not finished, or the Alienware is off | Wait a minute and reload. If it persists, check the Alienware (below) |
| Someone changes the page on `main` | The site redeploys with the current address | Nothing |
| The token expires or is deleted | Uploads fail; the old site keeps running with its last address | Isabelle makes a new token (Part 1), Cole replaces `CLOUDFLARE_API_TOKEN` (Part 2) |
| Change the access code | The code is in `.demo_code` on the Alienware | Edit the file, then `bash backend/run_local.sh stop && bash backend/run_local.sh`. Everyone enters the new code once |
| Take the site off the backend | | `touch .demo_no_publish` (stop updating the site) or `touch .demo_no_tunnel` (no public backend at all) |

## Checks on the Alienware

```bash
cd ~/Desktop/cv_project_LipScribe
cat .demo_url                          # current tunnel address
cat .demo_url_published                # the address the site was last told about (should match)
tail -5 logs/demo_up.log               # "published ... to the backend-url branch" lines
curl -s "$(cat .demo_url)/health"      # {"ok":true, ... all four models}
```

Republish by hand: `bash backend/publish_backend_url.sh "$(cat .demo_url)"`.
