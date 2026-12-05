# Prompt for Claude Code: build the pitch deck as a live GitHub Pages site

Copy everything below the line into Claude Code, in a folder that holds a copy of our project repo.

---

You are building the pitch presentation for our hackathon team. It is an HTML slide deck, published on GitHub Pages so it opens from a link on any laptop or phone. It must look polished and feel live. It is NOT a PowerPoint file.

## Context

- Event: AI Hackathon × Capgemini, START Stuttgart. Case 3, "Agentic AutoML".
- Pitch: today at 20:10. 6 minutes, hard stop. Slides must be finished by 18:15, because timed dry runs start then.
- Product: four AI agents (Profiler, Modeler, Evaluator, Packager) turn any table into a tested, ready-to-run machine learning project. Agents decide what things mean; Python does the maths. If an agent fails, a safe rule takes over.
- I am not the builder. Vamshi owns the code and the git repo. I only make the deck.

## Step 1. Read everything first, then plan. Do not write slides yet.

Read these files in the project folder, fully:

1. `STATUS.md`: the current state and the decisions behind it. Read this first.
2. `PRESENTATION_GUIDE.md`: the story, the slide order, the timing and the numbers we are allowed to say.
3. `presentation/deck.html`: the existing 8-slide deck. Keep its story and structure; we are upgrading it, not starting over.
4. `docs/solo_timings.md`: the newest measured run times, scores and costs.
5. `docs/reusability_results.md`: the same command run on 5 different datasets.
6. `docs/results_for_pitch.md`, if it exists.
7. `PLAN.md` §4 (agents), §6 (evaluation) and §12 (pitch).
8. `docs/problem_brief.md` and `docs/data_dictionary.md`: the problem in the organizers' words.
9. `automl_tabular_architecture.md` and `README.md`.

Then give me a short plan, one line per slide: title, the one message, and the number or diagram it shows. Wait for my OK before you build.

## Step 2. Rules for the content (most important)

- **Every number must come from those files.** Never invent, round up or "improve" a number. Next to each number, keep an HTML comment that names the file it came from, for example `<!-- docs/solo_timings.md -->`.
- If two files disagree, the newest one wins (`docs/solo_timings.md` and `STATUS.md` are newer than `PRESENTATION_GUIDE.md` and `deck.html`). List every disagreement for me at the end.
- **The newest numbers (from `docs/solo_timings.md`) are:**
  - Final model: a blend, grouped cross-validation macro-F1 about **0.96** (four runs: 0.961 to 0.966; the submitted run scored 0.961). Show it as 0.96.
  - Official DecisionTree baseline: **0.912**.
  - A model that is one setting wrong collapses to **under 0.25** in the 40-second demo (0.12–0.25 measured). The Evaluator catches it and recovers to about **0.97**. That is the demo.
  - Full run: about **3.5 minutes** (194–209 s). Forced demo: about **40 seconds** (38–42 s).
  - AI cost: about **$0.0017 per run** (less than a fifth of a cent). Compute: about **€0.02 per run**.
  - With the AI switched off, the safe fallback rules still score 0.9645. The pipeline never breaks.
  - Ask me before using any number that is not in this list or in the files.
- **Be honest about the agents.** They do not raise the score; the score is the same with or without them. Their value is: catching leaked columns, catching and fixing a broken model, explaining every decision in plain words, and working on any table without changes. The deck must say this.
- **Privacy:** the AI only sees column names, statistics and the data dictionary, never rows or cell values. Say this on a slide.
- Short text. One idea per slide, one big number or one diagram, at most 3 short lines. The speaker talks; the slide supports.

## Step 3. Slides (about 8, fitting 6 minutes)

1. Title: team name, one-line promise.
2. Problem: 16 buying contacts, the rule engine broke, every new table still needs a data scientist.
3. Our answer: an animated pipeline diagram: data → Profiler → Modeler → Evaluator → Packager → ready project. Each step lights up in turn.
4. Demo: a big "live demo" slide with a placeholder for the backup video (`demo.mp4`, which Vamshi records). Use a `<video>` tag that still looks fine if the file is missing.
5. Results: 0.96 against 0.91 as an animated bar, plus run time and cost.
6. Why agents, not a script: the collapse-and-recovery story (0.13 → 0.97) as an animated chart.
7. Works on any table: the results from `docs/reusability_results.md` as a small table or chart.
8. Next steps, and a thank-you slide with the GitHub link.

## Step 4. Design and tech

- Plain HTML, CSS and JavaScript. Use no build step, no npm and no framework. One `index.html`, plus `style.css` and `slides.js` if that keeps it cleaner. It must work when opened straight from disk and on GitHub Pages.
- Navigation: arrow keys, space, click, and swipe on phones. Show a slide number and a thin progress bar. Press `F` for fullscreen. Press `S` to open speaker notes in a second window, with each slide's notes and its time budget from `PRESENTATION_GUIDE.md`.
- Look: dark, modern and calm. Use one accent colour, large type and lots of space. Charts and the pipeline animate in when their slide appears: subtle, under 1 second, no bouncing. Respect `prefers-reduced-motion`.
- Draw charts with inline SVG or CSS. No chart libraries from a CDN: the venue Wi-Fi may fail. Use only system fonts, or a font file stored in the repo.
- Readable from the back of a room: body text at least 28 px on a 1080p projector, and good contrast.
- Test it at 1920×1080, on a laptop screen and on a phone, and fix anything that overflows.

## Step 5. Publish on GitHub Pages, safely

- **Do not push to Vamshi's project repo, and do not change any file in it.** Only read it.
- Create a NEW, separate, public repo on my own GitHub account, for example `agentic-automl-pitch`. Put only the deck files in it.
- **Never copy these into the new repo:** any CSV or dataset, `data/`, the zip, `.env` or any key, `runs/`, or code from the project. Before every push, check for anything that looks like a key (`sk-or-`, `OPENROUTER`) and for CSV files. If you find any, stop and tell me.
- Turn on GitHub Pages (Settings → Pages → deploy from branch `main`, folder `/`). Give me the live link, and open it to check that it loads.
- Ask me before every push, because it makes the site public.

## Step 6. When you are done, tell me

- The live link.
- A table of every number on the slides and the file it came from.
- Any disagreements you found between files.
- How to present: the keys, how to open the speaker notes, and what to do if the Wi-Fi fails. (Answer: open `index.html` from a USB stick or the downloaded zip.)
