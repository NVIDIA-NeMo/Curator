// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
let boundary = 'curation';
const platforms = [...document.querySelectorAll('[data-toggle-platform]')].map(button => button.dataset.togglePlatform);
const visible = new Set(platforms);
function updateView() {
  for (const element of document.querySelectorAll('[data-platform]')) {
    element.hidden = !visible.has(element.dataset.platform);
  }
  for (const group of document.querySelectorAll('.stage-group')) {
    const rows = [...group.querySelectorAll('.stage-row')];
    const selected = rows.filter(row => visible.has(row.dataset.platform));
    group.hidden = boundary === 'curation' && group.dataset.boundary === 'acquisition';
    const shared = [...group.querySelectorAll('.shared-cell')];
    const anchor = selected[0] || rows[0];
    shared.reverse().forEach(cell => { cell.rowSpan = selected.length || 1; anchor.insertBefore(cell, anchor.firstChild); });
    rows.forEach((row, index) => {
      row.hidden = !visible.has(row.dataset.platform) && !(visible.size === 0 && index === 0);
      for (const cell of row.querySelectorAll('td:not(.shared-cell):not(.no-platform-placeholder)')) cell.hidden = !visible.has(row.dataset.platform);
    });
    group.querySelector('.no-platform-placeholder').hidden = visible.size !== 0;
    const button = group.querySelector('.detail-toggle');
    if (button) document.getElementById(button.getAttribute('aria-controls')).hidden = !visible.size || button.getAttribute('aria-expanded') !== 'true';
  }
  document.getElementById('no-platforms').hidden = visible.size !== 0;
  for (const platform of platforms) document.querySelector('[data-toggle-platform="' + platform + '"]').setAttribute('aria-pressed', String(visible.has(platform)));
  for (const element of document.querySelectorAll('[data-curation-total]')) element.textContent = boundary === 'full' ? 'Incomplete' : element.dataset.curationTotal;
  for (const element of document.querySelectorAll('[data-curation-share]')) element.textContent = boundary === 'full' ? '—' : element.dataset.curationShare;
  for (const element of document.querySelectorAll('[data-curation-width]')) element.style.width = boundary === 'full' ? '0%' : element.dataset.curationWidth;

  for (const element of document.querySelectorAll('.boundary-description')) element.textContent = boundary === 'full' ? 'Full workflow unmeasured · download/extraction unavailable' : element.dataset.curationDescription;
  document.getElementById('boundary-note').textContent = boundary === 'full' ? 'Raw archive → curated output · download/extraction unmeasured · full totals and shares unavailable' : "Sequential materialized stages · pre-extracted / staged text · share of each platform's curation total";
  document.getElementById('full').setAttribute('aria-pressed', String(boundary === 'full'));
  document.getElementById('curation').setAttribute('aria-pressed', String(boundary === 'curation'));
  updateLabel();
}
function activeButtons() {
  return [...document.querySelectorAll('.detail-toggle')].filter(button => visible.size && !button.closest('.stage-group').hidden);
}
function setExpanded(button, expanded) {
  button.setAttribute('aria-expanded', String(expanded));
  button.querySelector('span').textContent = expanded ? '−' : '+';
  document.getElementById(button.getAttribute('aria-controls')).hidden = !expanded;
}
function updateLabel() {
  const buttons = activeButtons();
  document.getElementById('expand').disabled = buttons.length === 0;
  document.getElementById('expand').textContent = buttons.length && buttons.every(b => b.getAttribute('aria-expanded') === 'true') ? 'Collapse all details' : 'Expand all details';
}
for (const button of document.querySelectorAll('.detail-toggle')) {
  button.addEventListener('click', () => { setExpanded(button, button.getAttribute('aria-expanded') !== 'true'); updateLabel(); });
}
document.getElementById('expand').addEventListener('click', () => {
  const buttons = activeButtons();
  const expand = buttons.some(b => b.getAttribute('aria-expanded') !== 'true');
  buttons.forEach(b => setExpanded(b, expand)); updateLabel();
});
for (const platform of platforms) document.querySelector('[data-toggle-platform="' + platform + '"]').addEventListener('click', () => {
  if (visible.has(platform)) visible.delete(platform); else visible.add(platform);
  updateView();
});
for (const next of ['full', 'curation']) document.getElementById(next).addEventListener('click', () => { boundary = next; updateView(); });
updateView();
