# 05. Deployment on GitHub Pages (free)

The site becomes live at `https://<your-github-username>.github.io/signspeak/`. GitHub Pages gives HTTPS automatically, which the camera needs. Deploy the first version on Friday night with the demo model, then just push again when the real model arrives.

## Option A: command line

From inside the `signspeak` folder:

```bash
git init
git add .
git commit -m "SignSpeak: first version"
git branch -M main
```

Create an empty **public** repository named `signspeak` on https://github.com/new (no README, no .gitignore). Then:

```bash
git remote add origin https://github.com/<your-github-username>/signspeak.git
git push -u origin main
```

The first push opens a browser window to sign in to GitHub.

## Option B: GitHub Desktop

1. File > Add Local Repository > choose the `signspeak` folder > "create a repository" if asked.
2. Write a summary ("first version") > **Commit to main**.
3. **Publish repository**. Untick "Keep this code private" (Pages is free only for public repos).

## Turn on GitHub Pages

1. On GitHub, open the repo > **Settings** > **Pages**.
2. Source: **Deploy from a branch**.
3. Branch: **main**, folder: **/ (root)** > **Save**.
4. Wait 1-2 minutes, then refresh the page. The live link appears at the top.

## Every update after that

```bash
git add .
git commit -m "Add trained model"     # describe what changed
git push
```

The live site updates in about a minute. If you don't see the change, press Ctrl+Shift+R to reload without the cache.

## Add Taieba as a collaborator (optional)

Repo > Settings > Collaborators > Add people > her GitHub username. Then she can push the model files herself.

## Checks on the live site

- [ ] The link opens over `https://`.
- [ ] Camera permission prompt appears and the camera works.
- [ ] DEMO MODEL badge is gone (once the real model is pushed).
- [ ] `https://<username>.github.io/signspeak/test.html` shows all PASS.
- [ ] Works on a phone (same link).

## Limits (none of these matter here)

Files must be under 100 MB each and the whole site well under 1 GB. This site is under 1 MB plus the model (the MLP is under 1 MB). Libraries load from free CDNs.

## Common problems

| Problem | Fix |
| --- | --- |
| 404 on the live link | Wait 2 minutes; check Settings > Pages shows the branch as `main` and folder `/ (root)`, and that `index.html` is in the repo's top level (not inside another folder) |
| Site works locally but the model doesn't load live | File name case: GitHub Pages is case-sensitive (`Model.json` ≠ `model.json`) |
| `models/mlp` folder missing on GitHub | Git ignores empty folders; keep the `.gitkeep` file inside it |
| Old version still showing | Ctrl+Shift+R, or open in a private window |

Next: [06_REPORT_AND_SLIDES.md](06_REPORT_AND_SLIDES.md)
