// Mermaid diagrams on every page, notebooks included.

// Material draws the diagrams with window.mermaid, which it loads on the first page that
// has one. Mermaid bundles a library that registers with require.js instead, when it is
// there (mkdocs-jupyter loads it on the notebook pages, and instant navigation keeps it),
// and then fails to start. Material gets a stand-in, which loads mermaid on the first
// diagram and runs it with require.js hidden: an inline script runs at once, so the scripts
// that need require.js, such as the widgets of a notebook, still find it. The stand-in then
// hands over to mermaid.
const settings = [];
let loading;

const standIn = {
  initialize: (config) => settings.push(config),
  render: (...args) => loadMermaid().then((mermaid) => mermaid.render(...args)),
};

function loadMermaid() {
  loading ??= fetch("https://unpkg.com/mermaid@11/dist/mermaid.min.js")
    .then((response) => response.text())
    .then((source) => {
      const define = window.define;
      const script = document.createElement("script");
      script.textContent = source;
      window.define = undefined;
      try {
        document.head.appendChild(script); // sets window.mermaid
      } finally {
        window.define = define;
        script.remove();
      }
      if (window.mermaid === standIn) {
        throw new Error("mermaid did not start");
      }
      settings.forEach((config) => window.mermaid.initialize(config));
      return window.mermaid;
    });
  return loading;
}

window.mermaid = standIn;

// nbconvert hides the diagrams of a notebook until its own script draws them, which races
// with Material and never runs after instant navigation: leave them to Material.
document$.subscribe(() => {
  for (const diagram of document.querySelectorAll(".jp-Mermaid")) {
    diagram.classList.remove("jp-Mermaid");
  }
});
