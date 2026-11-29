# LipScribe demo page (frontend)

One static page, no build step: `index.html`, `app.js` and `config.js`. It is
deployed to Cloudflare Pages (https://lipscribe.pages.dev). The backend it talks to is in
[`../backend/`](../backend/README.md), which also documents the WebSocket message format.
Deployment, step by step: [`../DEPLOYMENT.md`](../DEPLOYMENT.md).

| File | What it is |
|---|---|
| `index.html`, `app.js` | The page. Owner: Wakisa Isabelle. |
| `config.js` | The backend address the Pages copy uses by default (`window.LIPSCRIBE_BACKEND`). |
| `legacy.html` | The first page; it used the old `POST /caption` endpoint, which has been removed. |
| `deploy-pages.ps1` | Manual upload to Cloudflare Pages. |

## Using the page

1. Open the page and press **Turn on camera & mic**. Allow both when the browser asks.
2. Pick how you want captions:
   - **Live**: press the glowing button and talk normally. Words appear while you speak. Press it again (or Esc) to stop.
   - **Clip**: press the button and say one sentence. It stops by itself after 3 seconds, and the captions arrive 2–3 seconds later.
   - **Upload** (in Clip mode): choose a video file instead, of any length, even a whole film. It plays in the page while it uploads, and captions arrive in batches a little ahead of the picture. If playback catches up with them, the video pauses until they are ahead again. Pick the subtitle track (**Best of both**, **Ears only** or **Ears + lips**) and download it as an `.srt` file.
3. Pick the model:
   - **GRID sentences**: the six-word GRID commands, e.g. "bin blue at j five please".
   - **Any speech**: open vocabulary (experimental).
4. Read the results:
   - **Ears only** (sound alone) and **Ears + lips** (sound and lips) are shown side by side. Words where Ears only disagrees with Ears + lips are underlined in pink.
   - **Room noise** is measured automatically. The louder the room, the more the model leans on the lips.
   - **Add test noise before captioning** mixes MUSAN noise into the sound at the chosen level (10 to −10 dB) before the models hear it, the same noise as the test sets. It shows what the lips add when the sound gets bad.
   - In an upload, the small label under **Ears + lips** says whether the lips were used for the line playing now, and why not when they were not.
   - **Who the model trusted**: each bar is one frame (25 a second). Teal is the sound's share of the model's trust and pink is the lips' share.
   - **What the eyes saw**: the 96×96 mouth crops the model used.

The page works on phones and laptops in Chrome, Edge, Firefox and Safari. Browsers only give a page the camera when it is opened on `https://…` or on `localhost`.

### Light and dark

The page follows the device's theme. Use the moon/sun button to switch, or add `?theme=dark` or `?theme=light` to the address.

## Which backend the page talks to

There is no pretend backend: the page always talks to the real one. It picks the address in this
order:

| Address | What it talks to |
|---|---|
| `…/?backend=wss://HOST/ws/live&code=CODE` | That backend. The address and the code are remembered in this browser. |
| `…/?backend=self&code=CODE` | The backend that served the page. |
| `…/?code=CODE` | The address in `config.js`. When the backend serves the page itself, this is the backend's own address. |
| `…/?backend=default` | Forgets a remembered `?backend=` address and goes back to `config.js`. |

`config.js` comes before a remembered address, so an old link (for example a quick-tunnel address)
cannot hide the deployed backend. If there is no address at all, the page says *LipScribe is not
connected yet* and does not record.

- `?run=clip` and `?mode=any` open the page in Clip mode or Any speech mode.

## Run it on your laptop

The page needs a backend. The simplest way is to let the backend serve it: run the backend
(`backend/README.md`) and open `http://localhost:<port>/?code=<code>`. To work on the page with
the files served from your laptop instead, point it at a running backend:

```bash
cd frontend
python -m http.server 8000
# then open http://localhost:8000/?backend=wss://<backend domain>/ws/live&code=<code>
```

## Put it online (Cloudflare Pages)

Run this once:

```bash
npx wrangler login
```

Then deploy, from the repository root, on Windows PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File frontend\deploy-pages.ps1
```

The page goes live at https://lipscribe.pages.dev. Only `index.html`, `app.js` and `config.js` are uploaded, never the backend code.

**Automatic deploys.** Cloudflare Pages is connected to this repository: every push to `main` rebuilds https://lipscribe.pages.dev, and every pull request gets a preview. The build command, `bash frontend/build_pages.sh`, adds the Alienware's current backend address to `config.js`, and the Alienware triggers a rebuild through a deploy hook whenever that address changes. So typing https://lipscribe.pages.dev reaches the live backend, and the page asks for the access code once. Setup and checks: [`../docs/PAGES_AUTO_DEPLOY.md`](../docs/PAGES_AUTO_DEPLOY.md).

**Avoid the manual upload:** `deploy-pages.ps1` uploads `config.js` without the backend address, so the site would show *not connected* until the next build. To rebuild by hand, use **Retry deployment** on the latest production deployment in the Cloudflare dashboard, or run `bash backend/publish_backend_url.sh "$(cat .demo_url)"` on the Alienware.
