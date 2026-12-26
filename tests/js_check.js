// Runs the JavaScript core of docs/index.html in Node and compares it with the
// Python reference values in assets/reference_values.json.
// Usage: node tests/js_check.js
const fs = require("fs");
const path = require("path");
const root = path.join(__dirname, "..");
const html = fs.readFileSync(path.join(root, "docs", "index.html"), "utf8");
const grab = id => html.match(new RegExp(`<script id="${id}"[^>]*>([\\s\\S]*?)</script>`))[1];
const DATA = JSON.parse(grab("data"));
const TFIDF = new Function(grab("core") + "; return TFIDF;")();
const ref = JSON.parse(fs.readFileSync(path.join(root, "assets", "reference_values.json"), "utf8"));

let worst = 0, checks = 0;
for (const variant of ["smooth_l2", "log10"]) {
  const model = TFIDF.buildModel(DATA.texts, DATA.stopwords, variant);
  if (model.vocab.length !== ref.vocab_size) throw new Error("vocabulary size differs");
  for (const [query, byVariant] of Object.entries(ref.queries)) {
    const js = model.query(query).scores, py = byVariant[variant];
    js.forEach((v, i) => { worst = Math.max(worst, Math.abs(v - py[i])); checks++; });
  }
  const refIdf = ref["idf_" + variant];
  for (const [w, v] of Object.entries(refIdf)) { worst = Math.max(worst, Math.abs(model.idf[model.index.get(w)] - v)); checks++; }
}
console.log(JSON.stringify({ checks, max_abs_diff: worst }));
if (worst > 1e-8) { console.error("JS and Python differ"); process.exit(1); }
