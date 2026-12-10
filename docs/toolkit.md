# Mad Data Studios: GitHub toolkit (first pass, 7 Dec 2026)

Status key: **Install now** / **Try** / **Reference only**. Read every third-party SKILL.md before installing; skills run with your permissions.

## 1. Getting the most out of Claude Code
| Repo | What it gives you | Status |
|---|---|---|
| anthropics/skills | Official example skills + the document skills (docx/pdf/pptx/xlsx). `/plugin marketplace add anthropics/skills` | Install now |
| obra/superpowers | Plan → test → debug workflow skills (brainstorming, TDD, systematic debugging, "verify before claiming done"). In the official plugin marketplace | Install now |
| hesreallyhim/awesome-claude-code | The main curated index of skills, hooks, slash commands, plugins | Reference only |
| ComposioHQ/awesome-claude-skills, VoltAgent/awesome-agent-skills, travisvn/awesome-claude-skills | Large skill directories to browse when you need something specific | Reference only |
| wshobson/agents | Ready-made subagents (code review, data, etc.); pick 2–3, don't install all | Try |
| agentskills/agentskills | The open Agent Skills spec, for writing your own channel skills | Reference only |

## 2. Reducing AI slop (scripts, descriptions, README, posts)
| Repo | What it does | Status |
|---|---|---|
| blader/humanizer | Rewrites text against ~24 patterns from Wikipedia's "Signs of AI writing" | Install now |
| hardikpandya/stop-slop | Phrase + structure + rhythm rules with before/after examples | Install now |
| Your own voice skill | Best fix of all: a skill built from your own scripts/narration so drafts sound like you | Build after video 1 |

## 3. Video production (Remotion pipeline)
| Repo | Use | Status |
|---|---|---|
| remotion-dev/skills | Official Remotion agent skills (best practices, captions, rendering). `npx skills add remotion-dev/skills` | Install now |
| m-bain/whisperX | Word-level timestamps for captions/karaoke subtitles from your narration | Install now |
| DanielSWolf/rhubarb-lip-sync | Mouth shapes for the character (already in plan) | Install later |
| digitalsamba/claude-code-video-toolkit | Remotion + FFmpeg skills for Claude Code, incl. logo watermark | Try |

## 4. Sports data (check each source's licence before showing data on YouTube)
| Repo | Sport | Status |
|---|---|---|
| nflverse/nflreadpy | NFL play-by-play, rosters, draft (replaces archived nfl_data_py) | Install for Super Bowl model |
| sportsdataverse/sportsdataverse-py | NBA, NFL, MLB, NHL, college (ESPN + league APIs) | Install |
| swar/nba_api | stats.nba.com wrapper | Try |
| martineastwood/penaltyblog | Soccer: Poisson/Dixon-Coles models, Elo/pi ratings, scrapers | Install for CL/WWC |
| PySport/kloppy + mplsoccer | Soccer event/tracking data + pitch plots | Try |
| theOehrly/Fast-F1 | F1 timing, telemetry, results | Install for F1 video |
| Cricsheet (cricsheet.org) | Ball-by-ball cricket (open data) | Install for IPL |

## 5. Modelling (ML / deep learning)
- Core: scikit-learn, LightGBM / XGBoost (already used), statsmodels.
- Bayesian (uncertainty bands viewers trust): PyMC, bambi.
- Deep learning only where it adds something: PyTorch for sequence models (point-by-point, play-by-play). For most outcome forecasts, ratings + gradient boosting beat neural nets on small sports data.
- Calibration/evaluation: scikit-learn calibration curves, log loss, Brier; keep the backtest-first habit.

## 6. Portfolio / repo structure
- drivendataorg/cookiecutter-data-science (v2, `ccds`): standard data-science project layout, recognised by hiring managers.

## 7. Repos Madhan sent (checked 9 Dec 2026)
| Repo | What it is | Licence | Verdict |
|---|---|---|---|
| heygen-com/hyperframes | HTML/CSS/JS → MP4 renderer (GSAP, Lottie, Three.js), agent skills + Claude Code plugin | Apache 2.0 | Try on one Short vs Remotion, then pick one main engine |
| openmontageinc/openmontage | Agentic video pipeline (research → script → assets → edit → render) on Remotion/HyperFrames/FFmpeg, approval gates | AGPLv3 | Reference / borrow ideas; don't let it write scripts (slop risk) |
| obra/superpowers | Plan/test/debug workflow skills | MIT | Install now (already on list) |
| paperclipai/paperclip | Self-hosted "AI company" control plane for teams of agents | MIT | Revisit in March 2027 (trial: Data + Editor agents). Subscription sign-in only, no API key |
| imsyy/yt-dlp-gui | Desktop GUI for yt-dlp | MIT | Only for your own uploads/reference; never reuse others' footage |
| resemble-ai/chatterbox | Open TTS with zero-shot voice cloning, watermarked output | MIT | Only to clone your own voice for pickups; disclose AI voice |
| cathrynlavery/diagram-design | Agent skill for editorial HTML/SVG diagrams, brand onboarding, PNG/SVG export | MIT | Install now (methods explainers, repo docs) |
| multica-ai/andrej-karpathy-skills (was forrestchang/…) | One CLAUDE.md / plugin with 4 rules: think first, simplicity, surgical changes, goal-driven | Free | Install now (append channel rules below it) |
| safishamsi/graphify | Turns a folder of code/docs/PDFs into a queryable knowledge graph + Claude hook | Free (`pip install graphifyy`) | Later (when repo/research folder is big). Code-only runs locally; docs/PDF/image extraction uses Claude, so check it uses your plan, not an API key |
| ManimCommunity/manim | Math/model animation engine (3Blue1Brown style) | MIT | Try for model-explainer segments |

## 8. Costs: free-only setup (checked 9 Dec 2026)
Rule: everything runs locally on the Mac, on the Claude plan and vidIQ plan you already pay for. No new subscriptions, API keys or cloud rendering.

| Tool | Cost | How to keep it free |
|---|---|---|
| Claude Code + all skills (anthropics/skills, superpowers, humanizer, stop-slop, diagram-design, remotion skills, hyperframes skills) | Free (uses your Claude plan) | Never set `ANTHROPIC_API_KEY` in your shell: Claude Code then bills the API instead of your plan |
| Remotion | Free for individuals and small companies (paid company licence only for larger teams) | Render locally; skip Remotion Lambda/cloud |
| HyperFrames | Free (Apache 2.0, no per-render fees) | Render locally; skip cloud/AWS Lambda rendering |
| OpenMontage | Free basic path (Piper TTS, free stock) | Add no provider keys (FAL, ElevenLabs, OpenAI, Runway…); set budget cap to $0 |
| Paperclip | Free software | Subscription sign-in, not API key; agent budgets $0; telemetry off |
| whisperX, Chatterbox, Manim | Free, local | Run on the Mac (slower without a GPU, still free). whisperX speaker diarisation needs a free Hugging Face token |
| yt-dlp GUI | Free | Own videos / private reference only |
| nflreadpy, sportsdataverse, nba_api, penaltyblog, FastF1, Cricsheet | Free open data | Check each licence before showing data on YouTube |
| scikit-learn, LightGBM, XGBoost, statsmodels, PyMC, PyTorch | Free | Train locally; small sports data doesn't need a cloud GPU |
| GitHub repo + Actions | Free for public repos | Keep the channel repo public |

Watch-outs: anything asking for a credit card, an API key, "cloud render" or "credits" is the paid path. vidIQ credits renew 28 Dec; keep using them sparingly.
