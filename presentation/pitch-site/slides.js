/* Agentic AutoML Pitch-Deck: Navigation, Sprechernotizen, kleine Animationen. Keine Abhängigkeiten. */
(function () {
  "use strict";

  var slides = Array.prototype.slice.call(document.querySelectorAll(".slide"));
  var total = slides.length;
  var current = -1;
  var progress = document.querySelector(".progress-fill");
  var counterNow = document.querySelector(".counter-now");
  var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var notesWin = null;
  var timerStart = null;

  function pad(n) { return (n < 10 ? "0" : "") + n; }
  // German decimal comma: 0.96 -> 0,96
  var comma = /^de/i.test(document.documentElement.lang || "");
  function num(x, dec) { var t = x.toFixed(dec); return comma ? t.replace(".", ",") : t; }
  document.querySelector(".counter-total").textContent = pad(total);

  /* ---------- slide switching ---------- */
  function go(n) {
    n = Math.max(0, Math.min(total - 1, n));
    if (n === current) return;
    if (current >= 0) {
      slides[current].classList.remove("active");
      pauseVideo(slides[current]);
    }
    current = n;
    var s = slides[current];
    void s.offsetWidth; // restart CSS transitions
    s.classList.add("active");
    progress.style.transform = "scaleX(" + (total > 1 ? current / (total - 1) : 1) + ")";
    counterNow.textContent = pad(current + 1);
    document.body.classList.toggle("on-cover", current === 0 || current === total - 1);
    try { history.replaceState(null, "", "#" + (current + 1)); } catch (e) { /* file:// in some browsers */ }
    countUp(s);
    replayLog(s);
    updateNotes();
  }
  function next() { go(current + 1); }
  function prev() { go(current - 1); }

  /* ---------- count-up numbers ---------- */
  function countUp(slide) {
    var els = slide.querySelectorAll("[data-count]");
    Array.prototype.forEach.call(els, function (el) {
      var target = parseFloat(el.getAttribute("data-count"));
      var dec = parseInt(el.getAttribute("data-decimals") || "0", 10);
      var final = num(target, dec);
      if (reduceMotion || !window.requestAnimationFrame) { el.textContent = final; return; }
      var t0 = null, dur = 750, delay = 200;
      function step(ts) {
        if (!slide.classList.contains("active")) { el.textContent = final; return; }
        if (t0 === null) t0 = ts + delay;
        var p = Math.min(1, Math.max(0, (ts - t0) / dur));
        var eased = 1 - Math.pow(1 - p, 3);
        el.textContent = p >= 1 ? final : num(target * eased, dec);
        if (p < 1) requestAnimationFrame(step);
      }
      el.textContent = num(0, dec);
      requestAnimationFrame(step);
      // Safety net: always land on the real number, even if animation frames are throttled.
      setTimeout(function () { el.textContent = final; }, delay + dur + 150);
    });
  }

  /* ---------- run-log replay on the demo slide (shown while demo.mp4 is missing) ---------- */
  var logTimer = null;
  function replayLog(slide) {
    var lines = slide.querySelectorAll(".runlog-lines li");
    if (!lines.length) return;
    clearTimeout(logTimer);
    var i = 0;
    Array.prototype.forEach.call(lines, function (li) { li.classList.remove("shown"); });
    if (reduceMotion) { Array.prototype.forEach.call(lines, function (li) { li.classList.add("shown"); }); return; }
    (function step() {
      if (!slide.classList.contains("active") || i >= lines.length) return;
      lines[i].classList.add("shown");
      i++;
      // Pause a little longer on the reject and accept lines so the audience can read them.
      var cls = lines[i - 1].className;
      logTimer = setTimeout(step, /bad|good/.test(cls) ? 1100 : 520);
    })();
  }

  /* ---------- demo video (run-log replay if demo.mp4 is missing) ---------- */
  var video = document.getElementById("demo-video");
  if (video) {
    var frame = video.parentNode;
    var markReady = function () { frame.classList.add("has-video"); };
    video.addEventListener("loadeddata", markReady);
    video.addEventListener("loadedmetadata", markReady);
    video.addEventListener("error", function () { frame.classList.remove("has-video"); });
    if (video.readyState >= 1) markReady();
  }
  function pauseVideo(slide) {
    var v = slide.querySelector("video");
    if (v && !v.paused) v.pause();
  }
  function toggleVideo() {
    var v = slides[current].querySelector("video");
    if (!v || !v.parentNode.classList.contains("has-video")) return false;
    if (v.paused) v.play(); else v.pause();
    return true;
  }

  /* ---------- fullscreen ---------- */
  function toggleFullscreen() {
    var d = document, el = d.documentElement;
    if (!d.fullscreenElement && !d.webkitFullscreenElement) {
      (el.requestFullscreen || el.webkitRequestFullscreen || function () {}).call(el);
    } else {
      (d.exitFullscreen || d.webkitExitFullscreen || function () {}).call(d);
    }
  }

  /* ---------- speaker notes window ---------- */
  var NOTES_CSS =
    "body{margin:0;background:#000000;color:#eef2f8;font:20px/1.45 'Segoe UI',system-ui,-apple-system,Arial,sans-serif;padding:24px 28px}" +
    ".top{display:flex;justify-content:space-between;align-items:baseline;gap:16px;border-bottom:1px solid #2b2b2b;padding-bottom:12px}" +
    ".num{color:#b4b4b4}.title{font-size:30px;font-weight:650;margin:6px 0 0}" +
    ".clock{font-size:44px;font-weight:700;font-variant-numeric:tabular-nums}.late{color:#fca5a5}.ok{color:#ff7a45}" +
    ".budget{margin:14px 0;font-size:22px}.budget b{color:#ff7a45}" +
    ".notes{font-size:26px;line-height:1.5;white-space:pre-line}" +
    ".next{margin-top:22px;color:#b4b4b4;border-top:1px solid #2b2b2b;padding-top:12px}" +
    "button{font:inherit;font-size:16px;background:#111111;color:#eef2f8;border:1px solid #2b2b2b;border-radius:8px;padding:6px 12px;cursor:pointer;margin-left:8px}" +
    ".keys{color:#767676;font-size:15px;margin-top:18px}";

  function openNotes() {
    if (notesWin && !notesWin.closed) { notesWin.focus(); return; }
    notesWin = window.open("", "agentic-automl-notes", "width=900,height=700");
    if (!notesWin) { alert("Pop-up blockiert. Pop-ups für diese Seite erlauben und dann erneut S drücken."); return; }
    var d = notesWin.document;
    d.open();
    d.write("<!DOCTYPE html><html lang='de'><head><meta charset='utf-8'><title>Sprechernotizen</title><style>" + NOTES_CSS +
      "</style></head><body><div class='top'><div><div class='num' id='n'></div><div class='title' id='t'></div></div>" +
      "<div><span class='clock' id='c'>0:00</span><button id='reset'>Timer neu starten</button></div></div>" +
      "<div class='budget' id='b'></div><div class='notes' id='notes'></div><div class='next' id='nx'></div>" +
      "<div class='keys'>Tasten funktionieren auch hier: → / Leertaste weiter · ← zurück · Der Timer startet, sobald Sie Folie 1 verlassen.</div></body></html>");
    d.close();
    d.getElementById("reset").addEventListener("click", function () { timerStart = Date.now(); tick(); });
    d.addEventListener("keydown", onKey);
    updateNotes();
  }

  function parseTime(s) { var p = s.trim().split(":"); return parseInt(p[0], 10) * 60 + parseInt(p[1], 10); }
  function fmt(sec) { sec = Math.max(0, Math.floor(sec)); return Math.floor(sec / 60) + ":" + ("0" + (sec % 60)).slice(-2); }

  function updateNotes() {
    if (current > 0 && timerStart === null) timerStart = Date.now();
    if (!notesWin || notesWin.closed) return;
    var d = notesWin.document, s = slides[current];
    var aside = s.querySelector(".notes");
    var budget = aside ? aside.getAttribute("data-time") : "";
    d.getElementById("n").textContent = "Folie " + (current + 1) + " von " + total;
    d.getElementById("t").textContent = s.getAttribute("data-title") || "";
    d.getElementById("b").innerHTML = budget ? "Zeitbudget: <b>" + budget + "</b>" : "";
    d.getElementById("notes").textContent = aside ? aside.textContent.replace(/^\s+|\s+$/gm, "").trim() : "";
    var nx = slides[current + 1];
    d.getElementById("nx").textContent = nx ? "Als Nächstes: " + nx.getAttribute("data-title") : "Letzte Folie";
    tick();
  }

  function tick() {
    if (!notesWin || notesWin.closed) return;
    var c = notesWin.document.getElementById("c");
    if (!c) return;
    var elapsed = timerStart === null ? 0 : (Date.now() - timerStart) / 1000;
    c.textContent = fmt(elapsed);
    var aside = slides[current].querySelector(".notes");
    var budget = aside && aside.getAttribute("data-time");
    var end = budget && budget.indexOf("–") > -1 ? parseTime(budget.split("–")[1]) : null;
    c.className = "clock " + (end !== null && elapsed > end ? "late" : "ok");
  }
  setInterval(tick, 500);

  /* ---------- input ---------- */
  function onKey(e) {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    var k = e.key;
    if (k === "ArrowRight" || k === "ArrowDown" || k === "PageDown" || k === " " || k === "Spacebar" || k === "Enter" && !isVideoSlide()) { e.preventDefault(); next(); }
    else if (k === "ArrowLeft" || k === "ArrowUp" || k === "PageUp" || k === "Backspace") { e.preventDefault(); prev(); }
    else if (k === "Home") { e.preventDefault(); go(0); }
    else if (k === "End") { e.preventDefault(); go(total - 1); }
    else if (k === "f" || k === "F") { toggleFullscreen(); }
    else if (k === "s" || k === "S") { openNotes(); }
    else if (k === "p" || k === "P" || k === "k" || k === "K" || (k === "Enter" && isVideoSlide())) { if (toggleVideo()) e.preventDefault(); }
  }
  function isVideoSlide() { return !!slides[current].querySelector("video"); }
  document.addEventListener("keydown", onKey);

  // Click / tap: right two thirds = next, left third = back. Links and the video keep their own clicks.
  document.addEventListener("click", function (e) {
    if (e.target.closest("a, button, video, .screen.has-video")) return;
    if (window.getSelection && String(window.getSelection())) return;
    if (e.clientX < window.innerWidth / 3) prev(); else next();
  });

  // Swipe on phones.
  var tx = null, ty = null;
  document.addEventListener("touchstart", function (e) {
    if (e.touches.length !== 1) return;
    tx = e.touches[0].clientX; ty = e.touches[0].clientY;
  }, { passive: true });
  document.addEventListener("touchend", function (e) {
    if (tx === null) return;
    var dx = e.changedTouches[0].clientX - tx, dy = e.changedTouches[0].clientY - ty;
    tx = null;
    if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(dy) * 1.2) {
      if (dx < 0) next(); else prev();
      suppressClick = true; setTimeout(function () { suppressClick = false; }, 400);
    }
  }, { passive: true });
  var suppressClick = false;
  document.addEventListener("click", function (e) { if (suppressClick) { e.stopImmediatePropagation(); } }, true);

  window.addEventListener("hashchange", function () { var n = parseInt(location.hash.slice(1), 10); if (n) go(n - 1); });
  window.addEventListener("beforeunload", function () { if (notesWin && !notesWin.closed) notesWin.close(); });

  /* ---------- start ---------- */
  var start = parseInt((location.hash || "").slice(1), 10);
  go(start ? start - 1 : 0);
})();
