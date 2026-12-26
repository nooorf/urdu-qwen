/* Page behaviour of the chat demo (demo/app.py puts this file in the page's <head>).

   1. The mood: "ink" (default) or "paper", kept in localStorage and set as data-mood on <html> before the first
      paint; demo/style.css holds the colours of each. The button marked data-gf-mood-toggle switches it.
   2. Direction: each paragraph and list of a message, each example and the text box get dir="auto", so Urdu runs
      right to left and English left to right in the same chat, and style.css can give Urdu lines the Nastaliq
      face through :dir(rtl). */
(() => {
  const KEY = "gf-mood";
  const root = document.documentElement;

  const stored = () => {
    try { return localStorage.getItem(KEY); } catch (e) { return null; }
  };

  // The switch says what a click will do; Gradio draws it after this script runs, so mark() calls this again.
  const label = (scope) => {
    const paper = root.dataset.mood === "paper";
    for (const b of scope.querySelectorAll("[data-gf-mood-toggle]")) {
      b.setAttribute("aria-pressed", String(paper));
      b.title = paper ? "Switch to ink (dark)" : "Switch to paper (light)";
    }
  };

  const apply = (mood) => {
    root.dataset.mood = mood;
    root.classList.toggle("dark", mood === "ink");      // Gradio's own dark rules follow the mood
    label(document);
  };

  apply(stored() === "paper" ? "paper" : "ink");

  document.addEventListener("click", (event) => {
    const button = event.target instanceof Element && event.target.closest("[data-gf-mood-toggle]");
    if (!button) return;
    const mood = root.dataset.mood === "paper" ? "ink" : "paper";
    try { localStorage.setItem(KEY, mood); } catch (e) { /* private mode: the choice lasts for this page */ }
    apply(mood);
  });

  const AUTO = ["p", "ul", "ol", "h1", "h2", "h3", "h4", "blockquote"].map((tag) => `#gf-chat .prose ${tag}`)
    .concat(".example-text", "#gf-composer textarea").join(", ");

  // Gradio writes dir="ltr" on its text box, so "no dir yet" is not the test: anything but "auto" is replaced.
  const auto = (el) => {
    if (el.getAttribute("dir") !== "auto") el.setAttribute("dir", "auto");
  };

  const mark = (node) => {
    if (!(node instanceof Element)) return;
    if (node.matches(AUTO)) auto(node);
    node.querySelectorAll(AUTO).forEach(auto);
    label(node);
  };

  const start = () => {
    apply(root.dataset.mood);                             // again once Gradio has set its own theme class
    mark(document.body);
    new MutationObserver((changes) => {
      for (const change of changes) {
        for (const node of change.addedNodes) mark(node);
      }
    }).observe(document.body, { childList: true, subtree: true });
    new MutationObserver(() => {
      const dark = root.dataset.mood !== "paper";
      if (root.classList.contains("dark") !== dark) root.classList.toggle("dark", dark);
    }).observe(root, { attributes: true, attributeFilter: ["class"] });
  };

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
