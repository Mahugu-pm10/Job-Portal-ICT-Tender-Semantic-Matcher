// TextMLModel.js - STEP 2: genuine machine learning written from scratch (no libraries, no cloud APIs).
// Trains in the browser at page load from CASE.training (labelled example texts in CaseKnowledge.js).
const LABELS = Object.keys(CASE.training);
const DOCS = LABELS.flatMap(l => CASE.training[l].map(t => [NLP.analyse(t).tokens, l, t]));   // [tokens, label, text]
const VOCAB = [...new Set(DOCS.flatMap(d => d[0]))];
const softmax = o => { const m = Math.max(...Object.values(o)), e = {}; let z = 0; for (const k in o) { e[k] = Math.exp(o[k] - m); z += e[k]; } for (const k in e) e[k] /= z; return e; };
const cos = (a, b) => { let d = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return d / (Math.sqrt(x * y) || 1); };
const IDF = {}; VOCAB.forEach(w => IDF[w] = Math.log((1 + DOCS.length) / (1 + DOCS.filter(d => d[0].includes(w)).length)) + 1);
const vec = toks => VOCAB.map(w => toks.filter(t => t === w).length * IDF[w]);   // TF-IDF vector

// k-Nearest Neighbours with TF-IDF vectors and cosine similarity: the k most similar training texts vote.
const ML = (() => {
  const V = DOCS.map(d => vec(d[0]));
  return { name: 'k-NN (TF-IDF cosine, k=' + (CASE.k || 3) + ')', classify(text) {
    const q = vec(NLP.analyse(text).tokens), o = {}; LABELS.forEach(l => o[l] = .01);
    V.map((v, i) => [cos(q, v), DOCS[i][1]]).sort((a, b) => b[0] - a[0]).slice(0, CASE.k || 3).forEach(([c, l]) => o[l] += c);
    const z = Object.values(o).reduce((a, b) => a + b, 0); for (const l in o) o[l] /= z; return o; } };
})();
