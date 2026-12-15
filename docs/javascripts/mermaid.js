// Mermaid diagrams, with the ELK layout.

// The theme draws the diagrams with window.mermaid, which it loads on the first page that
// has one, without the ELK layout the drawings of jaxspec ask for (it puts the links of
// one edge side by side). It gets a stand-in instead, which loads mermaid with ELK for the
// first diagram, once the font of the labels is there: they are measured as they are shown.
const MERMAID = "https://unpkg.com/mermaid@11/dist/mermaid.esm.min.mjs";
const ELK = "https://unpkg.com/@mermaid-js/layout-elk@0.2/dist/mermaid-layout-elk.esm.min.mjs";
const settings = [];
let loaded;

async function load() {
  const { default: mermaid } = await import(MERMAID);
  try {
    const { default: layouts } = await import(ELK);
    mermaid.registerLayoutLoaders(layouts);
  } catch (error) {
    console.warn("The ELK layout of mermaid could not be loaded:", error);
  }
  const font = getComputedStyle(document.body).getPropertyValue("--md-mermaid-font-family");
  await document.fonts.load(`16px ${font}`);
  settings.forEach((config) => mermaid.initialize(config));
  return mermaid;
}

window.mermaid = {
  initialize: (config) => settings.push(config),
  render: (id, text) => (loaded ??= load()).then((mermaid) => mermaid.render(id, text)),
};
