# Presentation guide (for the pitch team)

> ## ▶ [Open the slides (German, 10 slides)](https://vamshidharre.github.io/ai-hackathon-capgemini-stuttgart/presentation/pitch-site/)
> Click the link. → / Space = next slide · **F** = fullscreen · **S** = speaker notes · **P** = play the demo video (slide 4).
> This is the final deck. The older `presentation/deck.html` mentioned below is the earlier English draft.

**Pitch:** 8:10 PM, 6 minutes, 10% of the score. **Slides due:** 6:15 PM (dry runs start then).
**Format:** HTML pages that open in any browser. No PowerPoint, no install, nothing to break on the day.
**You do not need git or Python.** The slides are already built in `presentation/deck.html` (8 slides). You only change words in Notepad. Section 4 shows exactly how, step by step. When done, send the file back to Vamshi.

---

## 1. The story in one breath (learn this by heart)

> Retail teams route every product to one of 16 buying contacts, and the old rule engine broke. We built a team of four AI agents that turns any table into a tested, ready-to-run model, on its own. One agent reads the data, one picks the model, one checks the model isn't broken, one packages it. On the real data we score about 0.96, against 0.91 for the official baseline, for under a fifth of a cent of AI cost per run, and no data rows ever leave the computer.

---

## 2. What each slide is for (6 minutes)

The ready deck has 8 slides: title, problem, our answer, demo, results, why agents, works on any table, next steps. The table below is the timing to aim for when you speak.

| # | Slide | Time | What it says |
| :--- | :--- | :--- | :--- |
| 1 | **Problem** | 0:00 – 0:40 | Every SKU goes to one of 16 contacts. Rule engine broke. Classical ML is cheaper and keeps data in-house, but each new table still needs a data scientist. |
| 2 | **Our answer: four agents** | 0:40 – 1:40 | Diagram: data → Profiler → Modeler → Evaluator → Packager → ready project. "Agents decide meaning, Python does the math. If an agent fails, a safe rule takes over." |
| 3 | **Demo** | 1:40 – 3:40 | Live run or the backup video (Vamshi records it at 5:30). Point at: (a) the Profiler explaining which columns it dropped and why, (b) the Evaluator catching a broken model and fixing it, (c) the tests passing. |
| 4 | **Results** | 3:40 – 4:40 | The score table and the cost table below. |
| 5 | **Why agents, not a script?** | 4:40 – 5:20 | "The winning model is one setting away from under 0.25. Our Evaluator catches that, our Profiler catches leaked columns, and every decision comes with a reason." |
| 6 | **Next steps** | 5:20 – 6:00 | Read straight from a database table, warnings when new suppliers or waves appear, run on demand from the AI tool the team already uses. |

Keep each slide to **one idea, one big number or one diagram, and at most 3 short lines**. You talk; the slide supports.

---

## 3. Numbers you can use (verified, as of 2:30 PM)

Scores are "macro-F1": the average score across all 16 contacts, so small contacts count as much as big ones. 1.0 is perfect.

**Score on the real data**
| Model | Score |
| :--- | :--- |
| Guessing the most common contact | 0.05 |
| Official baseline (decision tree) | 0.91 |
| **Our four agents** | **0.96** (0.961 to 0.966 across runs) |

**The "broken model" demo**
| Step | Score |
| :--- | :--- |
| Model with a default setting | under 0.25 (ignores the small contacts) |
| Evaluator blocks it, switches on "class weights" | |
| Fixed model | 0.97 |

**Cost of one full run**
| Item | Value |
| :--- | :--- |
| AI (LLM) cost | about $0.0017 (under a fifth of a cent) |
| AI tokens | about 10,700 |
| Run time | about 3.5 minutes for a full run; the demo takes about 40 seconds |

**Works on other data too (same command, no code changes)**
| Dataset | Ours | Official-style baseline |
| :--- | :--- | :--- |
| Retail case (16 contacts) | 0.96 | 0.91 |
| Adult income (public, 2 classes) | 0.80 | 0.76 |
| Car evaluation (public, 4 classes) | 0.98 | 0.95 |
| Our own "nasty" test file with a hidden trap column | 0.40 | 0.37 |

On the nasty file the Profiler found the trap column on its own and removed it, saying it was "a downstream action taken after return". That's a great line for slide 5.

**Honesty slide line (judges like this):** "If you test the official baseline the easy way, it looks like 0.95. Tested properly, it's 0.91. We report the proper numbers."

All numbers above are final (updated after the final run; details in `docs/results_for_pitch.md`).

---

## 4. How to make the HTML slides (step by step, no experience needed)

**Good news: the deck is already made.** Vamshi has put a finished file with all 8 slides here: `presentation/deck.html`. You only change the words.

### What is an HTML file?
It's a normal text file that a web browser (Chrome, Edge) shows as a page. You edit it in Notepad like any text, and you look at it by double-clicking it.

### Step 1: Get the file
Ask Vamshi to send you `deck.html` (WhatsApp, email or USB stick). Save it in a new folder on your Desktop called `presentation`.

### Step 2: Look at it
Double-click `deck.html`. It opens in your browser. Press the **right arrow key** to go to the next slide and the **left arrow key** to go back. Press **F11** for full screen, and **F11** again to exit.

### Step 3: Change the text
1. **Right-click** `deck.html` → **Open with** → **Notepad**.
2. Each slide starts with a line like `<!-- ===== SLIDE 2: PROBLEM ===== -->`. Find the slide you want.
3. Change **only the words between the angle brackets**. Example: in `<p>The old rule engine broke.</p>`, change only `The old rule engine broke.` Never delete `<p>` or `</p>`.
4. Replace `TEAM NAME HERE` on slide 1 with your team name.
5. Save with **Ctrl+S**.
6. Go back to the browser and press **F5** to reload. You see your change.

### Step 4: If something looks broken
- **Press Ctrl+Z in Notepad** a few times to undo, save, and press F5 in the browser.
- The most common mistake is deleting a `<` or `>` by accident. Undo and try again.
- Still broken? Send the file to Vamshi. Never spend more than 5 minutes stuck.

### Step 5: Make a PDF backup (at the end)
In the browser press **Ctrl+P** → choose **"Save as PDF"** → **Save**. Only the current slide prints, so do this for each slide, or ask Vamshi for help.

### Rules for editing
- **One idea per slide.** At most 3 short lines.
- **Numbers only from section 3 of this guide.** Leave `[TBD]` where it says so.
- **Don't change anything below the line `<script>`.** That part makes the arrow keys work.

### For reference: the basic template
You don't need this if you use `deck.html`. It's the same structure, shown here so you can see how one slide is built.

```html
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Agentic AutoML · Case 3</title>
<style>
  body { margin: 0; font-family: Arial, sans-serif; background: #0f1b2d; color: #fff; }
  section { display: none; height: 100vh; box-sizing: border-box; padding: 8vh 10vw; }
  section.active { display: flex; flex-direction: column; justify-content: center; }
  h1 { font-size: 3.2em; margin: 0 0 0.4em; }
  h2 { font-size: 2.2em; margin: 0 0 0.6em; color: #5bc0eb; }
  p, li { font-size: 1.6em; line-height: 1.5; }
  .big { font-size: 5em; font-weight: bold; color: #5bc0eb; }
  table { font-size: 1.5em; border-collapse: collapse; }
  td, th { padding: 0.4em 1em; border-bottom: 1px solid #335; text-align: left; }
  .footer { position: fixed; bottom: 2vh; right: 3vw; opacity: 0.5; font-size: 1em; }
</style>
</head>
<body>

<section class="active">
  <h1>Agentic AutoML</h1>
  <p>Four AI agents that turn any table into a tested, ready-to-run model.</p>
</section>

<section>
  <h2>The problem</h2>
  <p>Every product goes to one of 16 buying contacts.<br>The old rule engine broke.</p>
</section>

<section>
  <h2>Results</h2>
  <table>
    <tr><th>Model</th><th>Score</th></tr>
    <tr><td>Official baseline</td><td>0.91</td></tr>
    <tr><td><b>Our agents</b></td><td><b>0.96</b></td></tr>
  </table>
</section>

<div class="footer">Team · Capgemini Case 3</div>

<script>
  const slides = document.querySelectorAll("section");
  let i = 0;
  function show(n) {
    slides[i].classList.remove("active");
    i = Math.max(0, Math.min(slides.length - 1, n));
    slides[i].classList.add("active");
  }
  document.addEventListener("keydown", e => {
    if (e.key === "ArrowRight" || e.key === " ") show(i + 1);
    if (e.key === "ArrowLeft") show(i - 1);
  });
</script>
</body>
</html>
```

- **To add a slide:** copy one `<section> ... </section>` block and change the text.
- **Images (diagram, screenshots):** put the file in `presentation/images/` and add `<img src="images/diagram.png" style="max-width:80%">` inside a section.
- **Big number style:** `<div class="big">0.96</div>`.
- **Present:** open `deck.html` in Chrome, press F11 for full screen, use the arrow keys.
- **Backup:** also export a PDF (Chrome: Ctrl+P → "Save as PDF") in case the laptop changes at the venue.

If you prefer, you can ask an AI assistant: "Make my deck.html prettier, keep one section per slide and the arrow-key script". Then check that every number still matches section 3.

---

## 5. Checklist and deadlines

| When | What | Who |
| :--- | :--- | :--- |
| Now – 5:00 PM | Build slides 1, 2, 5, 6 (no numbers that change). Slides 3 and 4 with `[TBD]` placeholders. | Pitch team |
| 5:30 PM | Vamshi sends final numbers and the backup demo video. Fill in the placeholders. | Vamshi → pitch team |
| 6:15 PM | Deck finished. Send the `presentation/` folder to Vamshi. | Pitch team |
| 6:15 – 7:15 PM | Two timed dry runs, each under 5:45. Cut words, not slides. | Everyone |
| 7:45 PM | Submission. | Vamshi |

**Rules:** no client data or screenshots of raw data rows on slides (column names and scores are fine). No API keys in screenshots. Every number on a slide must come from section 3 or from Vamshi.
