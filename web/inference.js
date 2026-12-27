// Predict with the same vocabulary, class order and log weights as section_model.py.
function predict(model, text) {
  const scores = model.log_priors.slice();
  const counts = new Map();
  let known = 0;
  for (const raw of text.match(/[A-Za-z]+/g) || []) {
    const word = raw.toLowerCase();
    if (!Object.prototype.hasOwnProperty.call(model.weights, word)) continue;
    const vector = model.weights[word];
    for (let i = 0; i < scores.length; i++) scores[i] += vector[i];
    counts.set(word, (counts.get(word) || 0) + 1);
    known++;
  }
  if (!known) return { label: null, known_tokens: 0, reason: 'No recognised words' };
  const [best, second] = scores.map((_, i) => i).sort((a,b) => scores[b] - scores[a] || a - b);
  const gains = [];
  for (const [word, count] of counts) {
    const weights = model.weights[word];
    const value = count * (weights[best] - weights[second]);
    if (value > 0) gains.push({ word, value });
  }
  gains.sort((a,b) => b.value - a.value || (a.word < b.word ? -1 : 1));
  return {
    label: model.labels[best],
    runner_up: model.labels[second],
    known_tokens: known,
    log_score_margin: Number((scores[best] - scores[second]).toFixed(3)),
    words_favouring_prediction: gains.slice(0, 5).map(({word, value}) => ({
      word, contribution: Number(value.toFixed(3))
    }))
  };
}

if (typeof module !== 'undefined' && module.exports) module.exports = { predict };
