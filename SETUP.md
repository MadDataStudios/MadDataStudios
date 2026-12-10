# Setting up the repo (one time)

1. On https://github.com/MadDataStudios create a **public** repo named exactly **`MadDataStudios`** (same as the username). GitHub shows a repo with your username as its name on your profile page, so this README becomes the front page of your profile. Leave "Add a README" unticked.
2. Upload everything in this folder (or `git init && git add . && git commit -m "Initial commit" && git push`).
3. Placeholders are filled (YouTube @MadDataStudios, maddatastudios@gmail.com; no LinkedIn).
4. Settings → Secrets and variables → Actions → **Variables** → add `YT_CHANNEL_ID` (starts with `UC…`; find it in YouTube Studio → Settings → Channel → Advanced).
5. Actions tab → "Refresh videos and scorecard" → **Run workflow**. After that it refreshes daily and whenever `predictions/ledger.csv` changes.
6. Optional: pin this repo on your GitHub profile, and add the repo link to your YouTube "About" section and video descriptions.

Before each video goes live: add its forecasts to `predictions/ledger.csv` with blank `outcome`, plus a `videos/NN-name/` folder from `videos/_template`.
